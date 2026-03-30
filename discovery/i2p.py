"""
discovery/i2p.py

I2P-based peer discovery через SAM bridge.
Идея: каждый узел публикует свой Yggdrasil-адрес через I2P,
чтобы найти друг друга анонимно.

Поток:
  1. Coordinator запускает I2P-сессию, получает I2P destination
  2. Публикует: {cluster_name} -> {ygg_addr}:{port} через I2P
  3. Воркеры подключаются к известному I2P destination координатора
  4. Coordinator возвращает свой ygg_addr
  5. Воркеры переключаются на прямое Yggdrasil соединение

Это называется "rendezvous via I2P, data via Yggdrasil".
"""

import asyncio
import logging
import json
from typing import Optional
from dataclasses import dataclass

logger = logging.getLogger("grove_p2p.discovery")

SAM_HOST = "127.0.0.1"
SAM_PORT = 7656  # Стандартный SAM bridge порт i2pd
GROVE_RENDEZVOUS_PORT = 7788  # Порт внутри I2P туннеля


@dataclass
class ClusterInfo:
    cluster_name: str
    coordinator_ygg_addr: str
    coordinator_port: int
    i2p_destination: str  # публичный I2P адрес координатора


class I2PSession:
    """
    Обёртка над SAM (Simple Anonymous Messaging) bridge.
    SAM — это локальный API i2pd для работы с I2P из приложений.

    Требует запущенного i2pd с включённым SAM:
        [sam]
        enabled = true
        address = 127.0.0.1
        port = 7656
    """

    def __init__(self, session_name: str, sam_host: str = SAM_HOST, sam_port: int = SAM_PORT):
        self.session_name = session_name
        self.sam_host = sam_host
        self.sam_port = sam_port
        self.destination: Optional[str] = None
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None

    async def connect(self) -> str:
        """
        Подключиться к SAM bridge и создать сессию.
        Возвращает наш I2P destination (публичный адрес в сети I2P).
        """
        logger.info(f"Подключаемся к SAM bridge {self.sam_host}:{self.sam_port}")

        self._reader, self._writer = await asyncio.open_connection(
            self.sam_host, self.sam_port
        )

        # SAM handshake
        await self._sam_hello()

        # Создаём сессию с новым ключом
        dest = await self._sam_create_session()
        self.destination = dest

        logger.info(f"I2P сессия создана. Destination: {dest[:20]}...")
        return dest

    async def _sam_hello(self):
        """SAM HELLO — согласование версии."""
        self._writer.write(b"HELLO VERSION MIN=3.1 MAX=3.3\n")
        await self._writer.drain()

        response = await self._reader.readline()
        response = response.decode().strip()
        logger.debug(f"SAM HELLO response: {response}")

        if "RESULT=OK" not in response:
            raise ConnectionError(f"SAM HELLO провалился: {response}")

    async def _sam_create_session(self) -> str:
        """Создать стриминговую сессию и получить наш destination."""
        cmd = (
            f"SESSION CREATE STYLE=STREAM "
            f"ID={self.session_name} "
            f"DESTINATION=TRANSIENT\n"
        )
        self._writer.write(cmd.encode())
        await self._writer.drain()

        response = await self._reader.readline()
        response = response.decode().strip()
        logger.debug(f"SAM SESSION response: {response}")

        if "RESULT=OK" not in response:
            raise ConnectionError(f"SAM SESSION CREATE провалился: {response}")

        # Парсим DESTINATION=...
        for part in response.split():
            if part.startswith("DESTINATION="):
                return part[len("DESTINATION="):]

        raise ValueError(f"Не нашли DESTINATION в ответе: {response}")

    async def connect_to(self, destination: str) -> tuple:
        """
        Открыть соединение к другому I2P узлу.
        Возвращает (reader, writer) для обмена данными.
        """
        # Для каждого соединения нужна отдельная SAM-сессия
        r, w = await asyncio.open_connection(self.sam_host, self.sam_port)

        # Hello
        w.write(b"HELLO VERSION MIN=3.1 MAX=3.3\n")
        await w.drain()
        await r.readline()

        # Connect
        cmd = f"STREAM CONNECT ID={self.session_name} DESTINATION={destination}\n"
        w.write(cmd.encode())
        await w.drain()

        response = (await r.readline()).decode().strip()
        if "RESULT=OK" not in response:
            raise ConnectionError(f"SAM STREAM CONNECT провалился: {response}")

        return r, w

    async def accept(self) -> tuple:
        """
        Принять входящее соединение.
        Возвращает (reader, writer, sender_destination).
        """
        r, w = await asyncio.open_connection(self.sam_host, self.sam_port)

        w.write(b"HELLO VERSION MIN=3.1 MAX=3.3\n")
        await w.drain()
        await r.readline()

        cmd = f"STREAM ACCEPT ID={self.session_name}\n"
        w.write(cmd.encode())
        await w.drain()

        # Первая строка — адрес отправителя
        sender_line = (await r.readline()).decode().strip()
        sender_dest = sender_line  # это сырой destination

        return r, w, sender_dest

    async def close(self):
        if self._writer:
            self._writer.close()


# ─── Coordinator Discovery ────────────────────────────────────────────────────

class I2PCoordinatorDiscovery:
    """
    Координатор публикует свой Yggdrasil-адрес через I2P.
    Воркеры подключаются к I2P-адресу и получают Ygg-адрес.
    """

    def __init__(self, cluster_name: str, ygg_addr: str, ygg_port: int):
        self.cluster_name = cluster_name
        self.ygg_addr = ygg_addr
        self.ygg_port = ygg_port
        self._session: Optional[I2PSession] = None
        self._running = False

    async def start(self) -> str:
        """
        Запустить I2P-сервис обнаружения.
        Возвращает I2P destination для публикации воркерам.
        """
        self._session = I2PSession(f"grove-coord-{self.cluster_name}")
        dest = await self._session.connect()
        self._running = True

        # Запускаем в фоне приём подключений от воркеров
        asyncio.create_task(self._serve_workers())

        logger.info(
            f"\n{'='*60}\n"
            f"I2P Discovery запущен!\n"
            f"Кластер: {self.cluster_name}\n"
            f"I2P destination (поделись с воркерами):\n{dest}\n"
            f"{'='*60}\n"
        )
        return dest

    async def _serve_workers(self):
        """Принимать подключения от воркеров и сообщать им Ygg-адрес."""
        while self._running:
            try:
                r, w, sender = await self._session.accept()
                asyncio.create_task(self._handle_worker(r, w, sender))
            except Exception as e:
                if self._running:
                    logger.error(f"Ошибка приёма воркера через I2P: {e}")
                await asyncio.sleep(1.0)

    async def _handle_worker(self, r, w, sender_dest: str):
        """Отправить воркеру Ygg-адрес координатора."""
        try:
            # Читаем запрос
            line = await asyncio.wait_for(r.readline(), timeout=10.0)
            request = json.loads(line.decode())

            if request.get("cluster") != self.cluster_name:
                response = {"error": "wrong cluster"}
            else:
                response = {
                    "ygg_addr": self.ygg_addr,
                    "ygg_port": self.ygg_port,
                    "cluster": self.cluster_name,
                }

            w.write((json.dumps(response) + "\n").encode())
            await w.drain()
            logger.info(f"Воркер {sender_dest[:16]}... получил Ygg-адрес")
        except Exception as e:
            logger.error(f"Ошибка при обслуживании воркера через I2P: {e}")
        finally:
            w.close()

    async def stop(self):
        self._running = False
        if self._session:
            await self._session.close()


class I2PWorkerDiscovery:
    """Воркер подключается к I2P-адресу координатора и получает его Ygg-адрес."""

    async def discover(
        self,
        coordinator_i2p_dest: str,
        cluster_name: str,
        timeout: float = 60.0,
    ) -> ClusterInfo:
        """
        Найти координатора через I2P.
        Возвращает ClusterInfo с Yggdrasil-адресом для реального соединения.
        """
        session = I2PSession(f"grove-worker-{cluster_name}")
        await session.connect()

        logger.info(f"Запрашиваем координатора через I2P...")
        r, w, _ = await asyncio.wait_for(
            session.connect_to(coordinator_i2p_dest),
            timeout=timeout,
        )

        # Запрос
        request = {"cluster": cluster_name}
        w.write((json.dumps(request) + "\n").encode())
        await w.drain()

        # Ответ
        line = await asyncio.wait_for(r.readline(), timeout=30.0)
        response = json.loads(line.decode())

        if "error" in response:
            raise ValueError(f"Ошибка от координатора: {response['error']}")

        await session.close()
        w.close()

        return ClusterInfo(
            cluster_name=cluster_name,
            coordinator_ygg_addr=response["ygg_addr"],
            coordinator_port=response["ygg_port"],
            i2p_destination=coordinator_i2p_dest,
        )


# ─── Fallback: ручное обнаружение ─────────────────────────────────────────────

class ManualDiscovery:
    """
    Без I2P — просто вручную скопировать Yggdrasil-адрес.
    Полезно для тестов или когда I2P не нужен.
    """

    @staticmethod
    def coordinator_info(ygg_addr: str, port: int) -> str:
        """Сформировать строку для передачи воркерам."""
        return f"grove-join {ygg_addr} {port}"

    @staticmethod
    def parse_join_string(join_str: str) -> tuple:
        """Распарсить строку от координатора."""
        parts = join_str.strip().split()
        if parts[0] == "grove-join":
            parts = parts[1:]
        if len(parts) != 2:
            raise ValueError(f"Неверный формат: '{join_str}'. Ожидается: 'grove-join <ygg_addr> <port>'")
        return parts[0], int(parts[1])
