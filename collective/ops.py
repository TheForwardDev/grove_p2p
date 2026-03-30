"""
collective/ops.py

Распределённые примитивы поверх Yggdrasil транспорта.
Реализуем ring all-reduce — оптимально для N узлов.

Ring All-Reduce:
  Вместо того чтобы все узлы слали данные координатору (bottleneck),
  данные идут по кольцу: 0→1→2→...→N→0
  Это даёт O(N) параллельную передачу вместо O(N) последовательной.

  Для малого N (2-8 машин) разница небольшая, но принцип правильный.
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from grove_p2p.transport.yggdrasil import PeerConnection

logger = logging.getLogger("grove_p2p.collective")


class CollectiveOps:
    """
    Коллективные операции для кластера.

    На координаторе (rank=0) хранятся соединения со всеми воркерами.
    На воркере (rank>0) хранится только соединение с координатором.

    Для простоты используем star topology (через координатора),
    а не ring — при небольшом N это почти не влияет на скорость.
    """

    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        # rank -> PeerConnection
        self._connections: Dict[int, "PeerConnection"] = {}
        self._barrier_count = 0

    def add_connection(self, peer_rank: int, conn: "PeerConnection"):
        self._connections[peer_rank] = conn
        logger.debug(f"Добавлено соединение с rank={peer_rank}")

    # ─── All-Reduce (среднее градиентов) ─────────────────────────────────────

    async def all_reduce_mean(
        self,
        arrays: Dict[str, np.ndarray],
        timeout: float = 120.0,
    ) -> Dict[str, np.ndarray]:
        """
        Усреднить numpy-массивы по всем узлам.
        Реализация через координатора (star topology).

        Coordinator: собирает от всех воркеров, усредняет, рассылает.
        Worker: отправляет координатору, получает усреднённое.
        """
        t_start = time.perf_counter()

        if self.rank == 0:
            result = await self._coordinator_all_reduce(arrays, timeout)
        else:
            result = await self._worker_all_reduce(arrays, timeout)

        dt = time.perf_counter() - t_start
        total_bytes = sum(a.nbytes for a in arrays.values())
        logger.debug(
            f"all_reduce_mean: {total_bytes / 1024:.1f} KB за {dt*1000:.0f} мс "
            f"(~{total_bytes / dt / 1024 / 1024:.1f} MB/s)"
        )
        return result

    async def _coordinator_all_reduce(
        self, my_arrays: Dict[str, np.ndarray], timeout: float
    ) -> Dict[str, np.ndarray]:
        """Координатор собирает массивы от всех воркеров и усредняет."""
        from grove_p2p.transport.yggdrasil import serialize_arrays, deserialize_arrays

        # Отправляем наши данные (как будто мы тоже воркер rank=0)
        all_arrays = [my_arrays]

        # Получаем от всех воркеров
        tasks = []
        for peer_rank, conn in self._connections.items():
            tasks.append(self._recv_reduce_data(conn, peer_rank, timeout))

        worker_data = await asyncio.gather(*tasks)
        all_arrays.extend(worker_data)

        # Усредняем
        keys = list(my_arrays.keys())
        averaged = {}
        for key in keys:
            stacked = np.stack([d[key] for d in all_arrays], axis=0)
            averaged[key] = stacked.mean(axis=0)

        # Рассылаем результат всем воркерам
        result_bytes = serialize_arrays(averaged)
        send_tasks = []
        for peer_rank, conn in self._connections.items():
            send_tasks.append(conn.send({
                "type": "reduce_result",
                "data": result_bytes,
            }))
        await asyncio.gather(*send_tasks)

        return averaged

    async def _recv_reduce_data(
        self, conn: "PeerConnection", peer_rank: int, timeout: float
    ) -> Dict[str, np.ndarray]:
        from grove_p2p.transport.yggdrasil import deserialize_arrays
        msg = await asyncio.wait_for(
            conn.recv_filtered("reduce_data"),
            timeout=timeout,
        )
        return deserialize_arrays(msg["data"])

    async def _worker_all_reduce(
        self, my_arrays: Dict[str, np.ndarray], timeout: float
    ) -> Dict[str, np.ndarray]:
        """Воркер: отправляем координатору, ждём усреднённый результат."""
        from grove_p2p.transport.yggdrasil import serialize_arrays, deserialize_arrays

        coord = self._connections[0]

        # Отправляем данные
        await coord.send({
            "type": "reduce_data",
            "data": serialize_arrays(my_arrays),
        })

        # Ждём результат
        msg = await asyncio.wait_for(
            coord.recv_filtered("reduce_result"),
            timeout=timeout,
        )
        return deserialize_arrays(msg["data"])

    # ─── Barrier ──────────────────────────────────────────────────────────────

    async def barrier(self, timeout: float = 60.0) -> None:
        """
        Синхронизационный барьер — все ждут, пока все дойдут до этой точки.
        """
        barrier_id = self._barrier_count
        self._barrier_count += 1

        if self.rank == 0:
            await self._coordinator_barrier(barrier_id, timeout)
        else:
            await self._worker_barrier(barrier_id, timeout)

        logger.debug(f"barrier #{barrier_id} пройден")

    async def _coordinator_barrier(self, barrier_id: int, timeout: float):
        """Ждать BARRIER от всех воркеров, затем разослать GO."""
        tasks = [
            conn.recv_filtered("barrier", timeout=timeout)
            for conn in self._connections.values()
        ]
        await asyncio.gather(*tasks)

        # Все дошли — разрешаем продолжить
        go_tasks = [
            conn.send({"type": "barrier_go", "id": barrier_id})
            for conn in self._connections.values()
        ]
        await asyncio.gather(*go_tasks)

    async def _worker_barrier(self, barrier_id: int, timeout: float):
        """Отправить BARRIER координатору, ждать GO."""
        coord = self._connections[0]
        await coord.send({"type": "barrier", "id": barrier_id})
        await asyncio.wait_for(
            coord.recv_filtered("barrier_go"),
            timeout=timeout,
        )

    # ─── Broadcast ────────────────────────────────────────────────────────────

    async def broadcast(
        self,
        arrays: Dict[str, np.ndarray],
        src: int = 0,
        timeout: float = 120.0,
    ) -> Dict[str, np.ndarray]:
        """
        Разослать массивы от src ко всем остальным.
        Обычно src=0 (координатор рассылает начальные веса).
        """
        from grove_p2p.transport.yggdrasil import serialize_arrays, deserialize_arrays

        if self.rank == src:
            # Рассылаем
            data = serialize_arrays(arrays)
            tasks = [
                conn.send({"type": "broadcast", "src": src, "data": data})
                for conn in self._connections.values()
            ]
            await asyncio.gather(*tasks)
            return arrays
        else:
            # Получаем от src
            conn = self._connections[src]
            msg = await asyncio.wait_for(
                conn.recv_filtered("broadcast"),
                timeout=timeout,
            )
            return deserialize_arrays(msg["data"])

    # ─── Stats ────────────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        return len(self._connections) > 0

    @property
    def connected_peers(self) -> List[int]:
        return sorted(self._connections.keys())
