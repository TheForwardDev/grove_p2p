"""
discovery/mdns.py

mDNS (Multicast DNS) — автоматическое обнаружение пиров в локальной сети.
Работает без интернета, без роутера (только свитч или WiFi AP).
Аналог Bonjour/Avahi для grove-p2p.

Протокол:
  - Coordinator объявляет себя через multicast 224.0.0.251:5353
  - Workers слушают и находят coordinator автоматически
  - После обнаружения — прямое TCP соединение

Требования:
  - Python 3.10+
  - Устройства в одной L2 сети (один WiFi AP или свитч)
  - Порт UDP 5353 не заблокирован (обычно открыт)

Использование:
    # Координатор:
    async with MDNSCoordinator("my-cluster", tcp_port=9999) as coord:
        await coord.wait_for_workers(n=2)

    # Воркер:
    async with MDNSWorker() as worker:
        info = await worker.find_coordinator("my-cluster")
        print(info.host, info.port)
"""

import asyncio
import socket
import struct
import logging
import time
import random
import string
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("grove_p2p.discovery.mdns")

# mDNS multicast группа (стандартная RFC 6762)
MDNS_ADDR  = "224.0.0.251"
MDNS_PORT  = 5353
MDNS_TTL   = 255

# Наш кастомный service type
GROVE_SERVICE = "_grove-p2p._tcp.local."

# Интервалы
ANNOUNCE_INTERVAL = 2.0   # секунды между объявлениями
DISCOVERY_TIMEOUT = 30.0  # максимум ждём координатора


@dataclass
class ClusterInfo:
    cluster_name: str
    host: str        # IPv4 адрес координатора
    port: int        # TCP порт
    rank: int = 0


# ── Простой DNS-like кодировщик ───────────────────────────────────────────────
# Используем упрощённый формат — не полный RFC 6762,
# а просто JSON в UDP пакете с magic-байтами.
# Это проще и достаточно для нашего случая.

MAGIC = b"GROVE1"  # 6 байт идентификатора

def encode_announce(cluster_name: str, host: str, port: int) -> bytes:
    """Упаковать объявление в UDP пакет."""
    import json
    payload = json.dumps({
        "cluster": cluster_name,
        "host": host,
        "port": port,
        "ts": time.time(),
    }).encode()
    return MAGIC + struct.pack(">H", len(payload)) + payload


def decode_announce(data: bytes) -> Optional[dict]:
    """Распаковать UDP пакет объявления."""
    import json
    if len(data) < 8 or data[:6] != MAGIC:
        return None
    length = struct.unpack(">H", data[6:8])[0]
    if len(data) < 8 + length:
        return None
    try:
        return json.loads(data[8:8+length])
    except Exception:
        return None


# ── Получить локальный IP ─────────────────────────────────────────────────────

def get_local_ip() -> str:
    """Получить IP адрес в локальной сети (не loopback)."""
    try:
        # Трик: открываем UDP сокет к 8.8.8.8 (не отправляем ничего)
        # и смотрим какой IP выбрала ОС
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def get_all_local_ips() -> list:
    """Получить все локальные IPv4 адреса кроме loopback."""
    import subprocess
    ips = []
    try:
        result = subprocess.run(
            ["ip", "-4", "addr", "show"],
            capture_output=True, text=True
        )
        for line in result.stdout.split("\n"):
            if "inet " in line and "127." not in line:
                addr = line.strip().split()[1].split("/")[0]
                ips.append(addr)
    except Exception:
        pass
    if not ips:
        ips = [get_local_ip()]
    return ips


# ── UDP Multicast транспорт ───────────────────────────────────────────────────

class MulticastSocket:
    """UDP multicast сокет для mDNS объявлений."""

    def __init__(self):
        self._sock: Optional[socket.socket] = None

    def open_sender(self) -> socket.socket:
        """Сокет для отправки multicast."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, MDNS_TTL)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        # Не блокирующий
        sock.setblocking(False)
        return sock

    def open_receiver(self) -> socket.socket:
        """Сокет для приёма multicast."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # SO_REUSEPORT если доступен (Linux)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except AttributeError:
            pass

        sock.bind(("", MDNS_PORT))

        # Вступаем в multicast группу
        mreq = struct.pack(
            "4sL",
            socket.inet_aton(MDNS_ADDR),
            socket.INADDR_ANY
        )
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        sock.setblocking(False)
        return sock


# ── Coordinator ───────────────────────────────────────────────────────────────

class MDNSCoordinator:
    """
    Координатор объявляет себя через mDNS.
    Воркеры его находят и подключаются.
    """

    def __init__(self, cluster_name: str, tcp_port: int = 9999):
        self.cluster_name = cluster_name
        self.tcp_port = tcp_port
        self.local_ip = get_local_ip()
        self._running = False
        self._announce_task: Optional[asyncio.Task] = None
        self._sender: Optional[socket.socket] = None

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *_):
        await self.stop()

    async def start(self):
        """Начать объявлять себя в сети."""
        self._running = True
        ms = MulticastSocket()
        self._sender = ms.open_sender()

        self._announce_task = asyncio.create_task(self._announce_loop())

        logger.info(
            f"mDNS coordinator: cluster='{self.cluster_name}' "
            f"host={self.local_ip} port={self.tcp_port}"
        )
        print(
            f"  📡 mDNS: объявляем кластер '{self.cluster_name}' "
            f"({self.local_ip}:{self.tcp_port})"
        )

    async def _announce_loop(self):
        """Периодически рассылать объявления."""
        packet = encode_announce(self.cluster_name, self.local_ip, self.tcp_port)
        loop = asyncio.get_event_loop()

        while self._running:
            try:
                await loop.run_in_executor(
                    None,
                    lambda: self._sender.sendto(packet, (MDNS_ADDR, MDNS_PORT))
                )
                logger.debug(f"mDNS announce sent ({len(packet)} bytes)")
            except Exception as e:
                logger.warning(f"mDNS announce error: {e}")

            await asyncio.sleep(ANNOUNCE_INTERVAL)

    async def stop(self):
        self._running = False
        if self._announce_task:
            self._announce_task.cancel()
            try: await self._announce_task
            except asyncio.CancelledError: pass
        if self._sender:
            self._sender.close()


# ── Worker ────────────────────────────────────────────────────────────────────

class MDNSWorker:
    """
    Воркер слушает mDNS объявления и находит координатора.
    """

    def __init__(self):
        self._receiver: Optional[socket.socket] = None

    async def __aenter__(self):
        ms = MulticastSocket()
        self._receiver = ms.open_receiver()
        return self

    async def __aexit__(self, *_):
        if self._receiver:
            self._receiver.close()

    async def find_coordinator(
        self,
        cluster_name: str,
        timeout: float = DISCOVERY_TIMEOUT,
    ) -> ClusterInfo:
        """
        Слушать mDNS и найти координатора с нужным именем кластера.
        """
        logger.info(f"mDNS: ищем координатора кластера '{cluster_name}'...")
        print(f"  🔍 mDNS: ищем '{cluster_name}' в локальной сети...")

        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout
        dots = 0

        while loop.time() < deadline:
            try:
                data = await asyncio.wait_for(
                    loop.run_in_executor(None, lambda: self._receiver.recv(1024)),
                    timeout=0.5,
                )
                info = decode_announce(data)
                if info and info.get("cluster") == cluster_name:
                    host = info["host"]
                    port = info["port"]
                    logger.info(f"mDNS: нашли координатора {host}:{port}")
                    print(f"\n  ✅ Нашли! {host}:{port}")
                    return ClusterInfo(
                        cluster_name=cluster_name,
                        host=host,
                        port=port,
                    )

            except asyncio.TimeoutError:
                # Показываем прогресс
                dots = (dots + 1) % 4
                print(f"\r  🔍 mDNS: ищем '{cluster_name}'" + "." * dots + "   ", end="", flush=True)
            except BlockingIOError:
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.debug(f"mDNS recv error: {e}")
                await asyncio.sleep(0.1)

        raise TimeoutError(
            f"Координатор '{cluster_name}' не найден за {timeout}с.\n"
            f"Убедись что координатор запущен в той же сети."
        )


# ── Scan: показать все кластеры в сети ────────────────────────────────────────

async def scan_local_clusters(timeout: float = 5.0) -> list:
    """
    Найти все grove-p2p кластеры в локальной сети.
    Возвращает список ClusterInfo.
    """
    ms = MulticastSocket()
    receiver = ms.open_receiver()
    loop = asyncio.get_event_loop()

    found = {}
    deadline = loop.time() + timeout
    print(f"  🔍 Сканируем локальную сеть {timeout:.0f}с...")

    while loop.time() < deadline:
        try:
            data = await asyncio.wait_for(
                loop.run_in_executor(None, lambda: receiver.recv(1024)),
                timeout=0.3,
            )
            info = decode_announce(data)
            if info:
                key = f"{info['host']}:{info['port']}"
                if key not in found:
                    found[key] = ClusterInfo(
                        cluster_name=info["cluster"],
                        host=info["host"],
                        port=info["port"],
                    )
                    print(f"  📡 Найден: '{info['cluster']}' @ {info['host']}:{info['port']}")
        except (asyncio.TimeoutError, BlockingIOError):
            pass
        except Exception as e:
            logger.debug(f"scan error: {e}")

    receiver.close()
    return list(found.values())
