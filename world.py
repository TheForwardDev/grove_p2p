"""
world.py

Главный объект World — хранит состояние кластера.
Аналог grove.init() из оригинального Grove.

Использование:
    world = await grove_p2p.init(
        role="coordinator",
        n_workers=2,
        port=9999,
        use_i2p=False,   # или True для анонимного обнаружения
    )

    # Или для воркера:
    world = await grove_p2p.init(
        role="worker",
        coordinator_addr="200:cafe:...",
        coordinator_port=9999,
    )
"""

import asyncio
import logging
import secrets
import time
from typing import Optional, Dict, List
import numpy as np

from grove_p2p.transport.yggdrasil import YggdrasilServer, connect_to_coordinator, PeerConnection
from grove_p2p.collective.ops import CollectiveOps
from grove_p2p.algorithms.diloco import DiLoCo, DiLoCoConfig, SparseLoCo, SparseLoCoConfig, Weights

logger = logging.getLogger("grove_p2p.world")


class World:
    """Состояние распределённого кластера."""

    def __init__(self, rank: int, world_size: int, collective: CollectiveOps):
        self.rank = rank
        self.world_size = world_size
        self._collective = collective
        self._step = 0

    @property
    def is_coordinator(self) -> bool:
        return self.rank == 0

    def is_available(self) -> bool:
        return self.world_size > 1

    # ─── Коллективные операции ────────────────────────────────────────────────

    async def average_gradients(self, grads: Weights) -> Weights:
        """All-reduce градиентов — основная операция синхронизации."""
        return await self._collective.all_reduce_mean(grads)

    async def barrier(self) -> None:
        """Подождать все узлы."""
        await self._collective.barrier()

    async def broadcast(self, arrays: Weights, src: int = 0) -> Weights:
        """Разослать массивы от src ко всем."""
        return await self._collective.broadcast(arrays, src=src)

    # ─── DiLoCo ───────────────────────────────────────────────────────────────

    def diloco(
        self,
        H: int = 500,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.9,
        quantize: bool = False,
    ) -> DiLoCo:
        """Создать DiLoCo optimizer для этого кластера."""
        config = DiLoCoConfig(
            H=H,
            outer_lr=outer_lr,
            outer_momentum=outer_momentum,
            quantize=quantize,
        )
        return DiLoCo(config, self._collective)

    def sparseloco(
        self,
        H: int = 30,
        topk: int = 64,
        chunk: int = 4096,
        outer_lr: float = 1.0,
    ) -> SparseLoCo:
        """Создать SparseLoCo optimizer (меньше трафика)."""
        config = SparseLoCoConfig(H=H, outer_lr=outer_lr, topk=topk, chunk=chunk)
        return SparseLoCo(config, self._collective)

    # ─── Stats ────────────────────────────────────────────────────────────────

    def __repr__(self):
        return (
            f"World(rank={self.rank}, world_size={self.world_size}, "
            f"peers={self._collective.connected_peers})"
        )


# ─── init() ───────────────────────────────────────────────────────────────────

async def init_coordinator(
    n_workers: int,
    port: int = 9999,
    use_i2p: bool = False,
    i2p_cluster_name: Optional[str] = None,
    cluster_token: Optional[str] = None,
) -> World:
    """
    Запустить узел как координатор (rank=0).
    Ждёт подключения n_workers воркеров.
    """
    world_size = n_workers + 1
    collective = CollectiveOps(rank=0, world_size=world_size)
    connections_received: List[PeerConnection] = []
    ready_event = asyncio.Event()
    _next_rank = 1  # автоназначение rank

    def on_worker_connect(conn: PeerConnection):
        nonlocal _next_rank
        # Если воркер не указал rank или указал дефолтный — назначаем автоматически
        if conn.peer_rank <= 0 or conn.peer_rank >= world_size:
            conn.peer_rank = _next_rank
        _next_rank = max(_next_rank, conn.peer_rank) + 1

        connections_received.append(conn)
        collective.add_connection(conn.peer_rank, conn)
        logger.info(f"Воркер rank={conn.peer_rank} подключился ({len(connections_received)}/{n_workers})")

        if len(connections_received) == n_workers:
            ready_event.set()

    # Генерируем токен если не задан — для защиты от несанкционированных подключений
    if cluster_token is None:
        cluster_token = secrets.token_urlsafe(16)

    server = YggdrasilServer(
        port=port, on_connect=on_worker_connect, cluster_token=cluster_token,
    )
    server._world_size = world_size  # передаём для handshake
    ygg_addr = await server.start()

    print(f"\n{'='*60}")
    print(f"🌲 grove-p2p coordinator запущен!")
    print(f"   Yggdrasil адрес: {ygg_addr}")
    print(f"   Порт: {port}")
    print(f"   Токен кластера: {cluster_token}")
    print(f"   Ожидаем {n_workers} воркеров...")
    print(f"\n   Команда для воркеров:")
    print(f"   grove-p2p join {ygg_addr} {port} --token {cluster_token}")

    if use_i2p:
        from grove_p2p.discovery.i2p import I2PCoordinatorDiscovery
        cluster_name = i2p_cluster_name or f"grove-{int(time.time())}"
        discovery = I2PCoordinatorDiscovery(cluster_name, ygg_addr, port)
        i2p_dest = await discovery.start()
        print(f"\n   I2P destination (анонимное обнаружение):")
        print(f"   {i2p_dest}")

    print(f"{'='*60}\n")

    # Ждём всех воркеров
    logger.info(f"Ждём {n_workers} воркеров...")
    await ready_event.wait()
    logger.info("Все воркеры подключились!")

    world = World(rank=0, world_size=n_workers + 1, collective=collective)
    print(f"✅ Кластер готов: {world}\n")
    return world


async def init_worker(
    coordinator_addr: str,
    coordinator_port: int = 9999,
    my_rank: Optional[int] = None,
    use_i2p: bool = False,
    coordinator_i2p_dest: Optional[str] = None,
    cluster_name: Optional[str] = None,
    cluster_token: Optional[str] = None,
) -> World:
    """
    Запустить узел как воркер.
    Подключается к координатору по Yggdrasil-адресу.
    """

    # Если используем I2P для обнаружения
    if use_i2p and coordinator_i2p_dest:
        from grove_p2p.discovery.i2p import I2PWorkerDiscovery
        discovery = I2PWorkerDiscovery()
        info = await discovery.discover(
            coordinator_i2p_dest,
            cluster_name or "grove",
        )
        coordinator_addr = info.coordinator_ygg_addr
        coordinator_port = info.coordinator_port
        logger.info(f"Обнаружен координатор через I2P: {coordinator_addr}:{coordinator_port}")

    # Определяем rank (можно задать вручную или получить от координатора)
    requested_rank = my_rank or 1

    print(f"\n{'='*60}")
    print(f"🌿 grove-p2p worker подключается...")
    print(f"   Координатор: {coordinator_addr}:{coordinator_port}")
    print(f"{'='*60}\n")

    conn = await connect_to_coordinator(
        coordinator_addr, coordinator_port, requested_rank,
        cluster_token=cluster_token,
    )

    # Используем rank и world_size, назначенные координатором
    rank = getattr(conn, 'assigned_rank', requested_rank)
    world_size = getattr(conn, 'server_world_size', 2) or 2

    collective = CollectiveOps(rank=rank, world_size=world_size)
    collective.add_connection(0, conn)

    world = World(rank=rank, world_size=world_size, collective=collective)
    print(f"✅ Подключились к координатору: {world}\n")
    return world


async def init_local() -> World:
    """Режим одного устройства — без сети."""
    collective = CollectiveOps(rank=0, world_size=1)
    return World(rank=0, world_size=1, collective=collective)
