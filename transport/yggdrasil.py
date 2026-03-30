"""
transport/yggdrasil.py

Yggdrasil — это просто прозрачная IPv6 сеть.
Нам не нужно никаких специальных библиотек — обычные asyncio сокеты.

Протокол:
  [4 байта big-endian uint32 = длина] [payload bytes]

Payload — msgpack-сериализованный dict:
  {
    "type": "gradient" | "barrier" | "handshake" | ...,
    "rank": int,
    "data": bytes | None
  }
"""

import asyncio
import hmac
import struct
import logging
import socket
from typing import Callable, Dict, Optional, Tuple
import numpy as np

try:
    import msgpack
except ImportError:
    raise ImportError(
        "msgpack is required for grove-p2p transport. "
        "Install it: pip install msgpack"
    )

logger = logging.getLogger("grove_p2p.transport")


# ─── Сериализация ────────────────────────────────────────────────────────────

def _encode(obj: dict) -> bytes:
    return msgpack.packb(obj, use_bin_type=True)


def _decode(data: bytes) -> dict:
    return msgpack.unpackb(data, raw=False)


def serialize_arrays(arrays: Dict[str, np.ndarray]) -> bytes:
    """Сериализуем dict numpy-массивов в bytes."""
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def deserialize_arrays(data: bytes) -> Dict[str, np.ndarray]:
    import io
    buf = io.BytesIO(data)
    npz = np.load(buf, allow_pickle=False)
    return {k: npz[k] for k in npz.files}


# ─── Framing ─────────────────────────────────────────────────────────────────

async def _send_message(writer: asyncio.StreamWriter, msg: dict) -> None:
    """Отправить сообщение с length-prefix framing."""
    payload = _encode(msg)
    header = struct.pack(">I", len(payload))
    writer.write(header + payload)
    await writer.drain()


async def _recv_message(reader: asyncio.StreamReader) -> dict:
    """Получить сообщение с length-prefix framing."""
    header = await reader.readexactly(4)
    length = struct.unpack(">I", header)[0]
    if length > 256 * 1024 * 1024:  # 256 MB sanity check
        raise ValueError(f"Слишком большое сообщение: {length} байт")
    payload = await reader.readexactly(length)
    return _decode(payload)


# ─── Connection ───────────────────────────────────────────────────────────────

class PeerConnection:
    """
    Одно соединение с пиром.
    Используется как coordinator→worker и worker→coordinator.
    """

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        peer_rank: int,
        peer_addr: str,
    ):
        self.reader = reader
        self.writer = writer
        self.peer_rank = peer_rank
        self.peer_addr = peer_addr
        self._recv_queues: Dict[str, asyncio.Queue] = {}
        self._default_queue: asyncio.Queue = asyncio.Queue()
        self._recv_task: Optional[asyncio.Task] = None
        self._closed = False

    def _get_queue(self, msg_type: str) -> asyncio.Queue:
        """Получить или создать очередь для конкретного типа сообщений."""
        if msg_type not in self._recv_queues:
            self._recv_queues[msg_type] = asyncio.Queue()
        return self._recv_queues[msg_type]

    async def start(self):
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def _recv_loop(self):
        try:
            while True:
                msg = await _recv_message(self.reader)
                msg_type = msg.get("type", "")
                if msg_type in self._recv_queues:
                    await self._recv_queues[msg_type].put(msg)
                else:
                    await self._default_queue.put(msg)
        except (asyncio.IncompleteReadError, ConnectionResetError):
            logger.warning(f"Соединение с rank={self.peer_rank} закрыто")
            self._closed = True
            # Сигнализируем всем очередям
            for q in self._recv_queues.values():
                await q.put(None)
            await self._default_queue.put(None)

    async def send(self, msg: dict) -> None:
        await _send_message(self.writer, msg)

    async def recv(self) -> Optional[dict]:
        msg = await self._default_queue.get()
        return msg  # None = соединение закрыто

    async def recv_filtered(self, msg_type: str, timeout: float = 300.0) -> dict:
        """Ждать сообщение конкретного типа (без livelock)."""
        q = self._get_queue(msg_type)

        # Перенести сообщения этого типа из default_queue (если пришли до регистрации)
        moved = []
        while not self._default_queue.empty():
            try:
                msg = self._default_queue.get_nowait()
                if msg is not None and msg.get("type") == msg_type:
                    await q.put(msg)
                else:
                    moved.append(msg)
            except asyncio.QueueEmpty:
                break
        for m in moved:
            await self._default_queue.put(m)

        try:
            msg = await asyncio.wait_for(q.get(), timeout=timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"Таймаут ожидания '{msg_type}' от rank={self.peer_rank}")
        if msg is None:
            raise ConnectionError(f"Пир rank={self.peer_rank} отключился")
        return msg

    async def close(self):
        if self._recv_task:
            self._recv_task.cancel()
        self.writer.close()
        try:
            await self.writer.wait_closed()
        except Exception:
            pass


# ─── Server ───────────────────────────────────────────────────────────────────

class YggdrasilServer:
    """
    TCP сервер на IPv6 (слушает на Yggdrasil-адресе или ::).
    Координатор запускает сервер, воркеры к нему подключаются.
    """

    def __init__(
        self,
        port: int,
        on_connect: Callable[[PeerConnection], None],
        host: str = "::",  # :: = все IPv6 интерфейсы, включая Yggdrasil
        cluster_token: Optional[str] = None,
    ):
        self.port = port
        self.host = host
        self.on_connect = on_connect
        self.cluster_token = cluster_token
        self._server: Optional[asyncio.Server] = None

    async def start(self) -> str:
        """Запустить сервер. Возвращает Yggdrasil/IPv6 адрес."""
        # Выбираем семейство по формату адреса
        if ":" in self.host or self.host == "::":
            family = socket.AF_INET6
        else:
            family = socket.AF_INET

        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.port,
            family=family,
        )
        addrs = [s.getsockname() for s in self._server.sockets]
        logger.info(f"Сервер слушает: {addrs}")

        # Находим наш Yggdrasil-адрес (200::/7)
        ygg_addr = self._find_ygg_address()
        return ygg_addr

    def _find_ygg_address(self) -> str:
        """Найти Yggdrasil-адрес (200::/7 — первый байт 0x02 или 0x03)."""
        import subprocess
        import ipaddress
        try:
            result = subprocess.run(
                ["ip", "-6", "addr", "show"],
                capture_output=True, text=True
            )
            for line in result.stdout.split("\n"):
                line = line.strip()
                if "inet6" in line:
                    addr = line.split()[1].split("/")[0]
                    try:
                        ip = ipaddress.ip_address(addr)
                        # Yggdrasil: 200::/7 — первый байт 0x02 или 0x03
                        if ip.packed[0] in (0x02, 0x03):
                            return addr
                    except ValueError:
                        continue
        except Exception:
            pass
        # Fallback — локальный адрес для тестов
        return "::1"

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ):
        peer_addr = writer.get_extra_info("peername")
        logger.info(f"Новое подключение от {peer_addr}")

        # Handshake: получаем rank воркера и проверяем токен
        try:
            hello = await asyncio.wait_for(_recv_message(reader), timeout=10.0)

            # Проверяем cluster token если задан
            if self.cluster_token:
                peer_token = hello.get("token", "")
                if not hmac.compare_digest(peer_token, self.cluster_token):
                    await _send_message(writer, {
                        "type": "hello_reject",
                        "reason": "invalid cluster token",
                    })
                    logger.warning(f"Отклонено подключение от {peer_addr}: неверный токен")
                    writer.close()
                    return

            peer_rank = hello.get("rank", -1)
            conn = PeerConnection(reader, writer, peer_rank, str(peer_addr))
            await conn.start()

            # Отвечаем с world_size и подтверждённым rank
            await _send_message(writer, {
                "type": "hello_ack",
                "rank": 0,
                "assigned_rank": peer_rank,
                "world_size": getattr(self, '_world_size', 0),
            })

            # Вызываем callback — поддерживаем и sync и async
            result = self.on_connect(conn)
            if asyncio.iscoroutine(result):
                asyncio.create_task(result)
        except Exception as e:
            logger.error(f"Ошибка handshake: {e}")
            writer.close()

    async def stop(self):
        if self._server:
            self._server.close()
            await self._server.wait_closed()


# ─── Client ───────────────────────────────────────────────────────────────────

async def connect_to_coordinator(
    ygg_addr: str,
    port: int,
    my_rank: int,
    timeout: float = 30.0,
    cluster_token: Optional[str] = None,
) -> PeerConnection:
    """
    Воркер подключается к координатору по Yggdrasil IPv6 адресу.
    Адрес выглядит как: 200:1234:5678:abcd::1
    """
    logger.info(f"Подключаемся к координатору {ygg_addr}:{port}")

    # Для IPv6 адрес нужно передавать без скобок в open_connection
    deadline = asyncio.get_event_loop().time() + timeout
    last_error = None

    while asyncio.get_event_loop().time() < deadline:
        try:
            # Выбираем семейство по формату адреса
            family = socket.AF_INET6 if ":" in ygg_addr else socket.AF_INET
            reader, writer = await asyncio.open_connection(
                ygg_addr,
                port,
                family=family,
            )
            # Handshake
            hello_msg = {"type": "hello", "rank": my_rank}
            if cluster_token:
                hello_msg["token"] = cluster_token
            await _send_message(writer, hello_msg)
            ack = await asyncio.wait_for(_recv_message(reader), timeout=10.0)

            if ack.get("type") == "hello_reject":
                raise ConnectionRefusedError(
                    f"Координатор отклонил подключение: {ack.get('reason', 'unknown')}"
                )
            if ack.get("type") != "hello_ack":
                raise ValueError(f"Неожиданный ответ: {ack}")

            conn = PeerConnection(reader, writer, peer_rank=0, peer_addr=ygg_addr)
            # Сохраняем метаданные из handshake
            conn.server_world_size = ack.get("world_size", 0)
            conn.assigned_rank = ack.get("assigned_rank", my_rank)
            await conn.start()

            logger.info(f"Подключились к координатору rank=0 @ {ygg_addr}")
            return conn

        except Exception as e:
            last_error = e
            logger.debug(f"Попытка подключения не удалась: {e}, повторяем...")
            await asyncio.sleep(2.0)

    raise ConnectionError(
        f"Не удалось подключиться к {ygg_addr}:{port} за {timeout}с. "
        f"Последняя ошибка: {last_error}"
    )
