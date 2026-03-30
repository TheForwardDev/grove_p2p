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
import struct
import logging
import socket
from typing import Callable, Dict, Optional, Tuple
import numpy as np

try:
    import msgpack
    _HAVE_MSGPACK = True
except ImportError:
    import pickle as _pickle
    _HAVE_MSGPACK = False

logger = logging.getLogger("grove_p2p.transport")


# ─── Сериализация ────────────────────────────────────────────────────────────

def _encode(obj: dict) -> bytes:
    if _HAVE_MSGPACK:
        return msgpack.packb(obj, use_bin_type=True)
    return _pickle.dumps(obj)


def _decode(data: bytes) -> dict:
    if _HAVE_MSGPACK:
        return msgpack.unpackb(data, raw=False)
    return _pickle.loads(data)


def serialize_arrays(arrays: Dict[str, np.ndarray]) -> bytes:
    """Сериализуем dict numpy-массивов в bytes."""
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def deserialize_arrays(data: bytes) -> Dict[str, np.ndarray]:
    import io
    buf = io.BytesIO(data)
    npz = np.load(buf)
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
        self._recv_queue: asyncio.Queue = asyncio.Queue()
        self._recv_task: Optional[asyncio.Task] = None

    async def start(self):
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def _recv_loop(self):
        try:
            while True:
                msg = await _recv_message(self.reader)
                await self._recv_queue.put(msg)
        except (asyncio.IncompleteReadError, ConnectionResetError):
            logger.warning(f"Соединение с rank={self.peer_rank} закрыто")
            await self._recv_queue.put(None)  # sentinel

    async def send(self, msg: dict) -> None:
        await _send_message(self.writer, msg)

    async def recv(self) -> Optional[dict]:
        msg = await self._recv_queue.get()
        return msg  # None = соединение закрыто

    async def recv_filtered(self, msg_type: str, timeout: float = 300.0) -> dict:
        """Ждать сообщение конкретного типа."""
        deadline = asyncio.get_event_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                raise TimeoutError(f"Таймаут ожидания '{msg_type}' от rank={self.peer_rank}")
            try:
                msg = await asyncio.wait_for(self._recv_queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                raise TimeoutError(f"Таймаут ожидания '{msg_type}' от rank={self.peer_rank}")
            if msg is None:
                raise ConnectionError(f"Пир rank={self.peer_rank} отключился")
            if msg.get("type") == msg_type:
                return msg
            # Не то сообщение — кладём обратно (переупорядочиваем)
            await self._recv_queue.put(msg)
            await asyncio.sleep(0.01)

    def close(self):
        if self._recv_task:
            self._recv_task.cancel()
        self.writer.close()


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
    ):
        self.port = port
        self.host = host
        self.on_connect = on_connect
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
        """Найти Yggdrasil-адрес (начинается с 200: или 300:)."""
        import subprocess
        try:
            result = subprocess.run(
                ["ip", "-6", "addr", "show"],
                capture_output=True, text=True
            )
            for line in result.stdout.split("\n"):
                line = line.strip()
                if "inet6" in line:
                    addr = line.split()[1].split("/")[0]
                    # Yggdrasil адреса: 200::/7 (первые биты 0000001x)
                    if addr.startswith("2") and ":" in addr and not addr.startswith("2001") and not addr.startswith("2a"):
                        return addr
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

        # Handshake: получаем rank воркера
        try:
            hello = await asyncio.wait_for(_recv_message(reader), timeout=10.0)
            peer_rank = hello.get("rank", -1)
            conn = PeerConnection(reader, writer, peer_rank, str(peer_addr))
            await conn.start()

            # Отвечаем
            await _send_message(writer, {"type": "hello_ack", "rank": 0})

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
            await _send_message(writer, {"type": "hello", "rank": my_rank})
            ack = await asyncio.wait_for(_recv_message(reader), timeout=10.0)

            if ack.get("type") != "hello_ack":
                raise ValueError(f"Неожиданный ответ: {ack}")

            conn = PeerConnection(reader, writer, peer_rank=0, peer_addr=ygg_addr)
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
