"""
test_distributed.py

Тест distributed режима: запускаем координатора и воркера
в одном процессе через asyncio, на localhost (::1).
"""

import asyncio
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grove_p2p.transport.yggdrasil import YggdrasilServer, connect_to_coordinator, PeerConnection
from grove_p2p.collective.ops import CollectiveOps
from grove_p2p.algorithms.diloco import DiLoCo, DiLoCoConfig


class SimpleModel:
    """Tiny model для теста."""
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            "W": rng.normal(0, 0.1, (16, 8)).astype(np.float32),
            "b": np.zeros(8, dtype=np.float32),
        }

    def step(self, lr=0.01):
        # Симулируем gradient step (просто шум)
        rng = np.random.default_rng()
        grads = {k: rng.normal(0, 0.01, v.shape).astype(np.float32) for k, v in self.params.items()}
        for k in self.params:
            self.params[k] -= lr * grads[k]
        return {"loss": float(rng.uniform(1.5, 2.5))}

    def get_weights(self):
        return {k: v.copy() for k, v in self.params.items()}

    def set_weights(self, w):
        self.params = {k: v.copy() for k, v in w.items()}


PORT = 19999

async def run_coordinator():
    """Координатор rank=0"""
    print("[COORD] Запускаем координатора...")

    coord_collective = CollectiveOps(rank=0, world_size=2)
    ready = asyncio.Event()
    worker_conn = None

    def on_worker(conn: PeerConnection):
        nonlocal worker_conn
        worker_conn = conn
        coord_collective.add_connection(conn.peer_rank, conn)
        print(f"[COORD] Воркер rank={conn.peer_rank} подключился!")
        ready.set()

    server = YggdrasilServer(port=PORT, on_connect=on_worker, host="::1")
    await server.start()
    print(f"[COORD] Сервер слушает порт {PORT}")

    # Ждём воркера
    await asyncio.wait_for(ready.wait(), timeout=15.0)

    # Инициализируем модель
    model = SimpleModel(seed=42)
    diloco_cfg = DiLoCoConfig(H=5, outer_lr=0.7, outer_momentum=0.9)
    diloco = DiLoCo(diloco_cfg, coord_collective)
    diloco.init(model.get_weights())

    print(f"[COORD] Начинаем обучение (H={diloco_cfg.H})")

    sync_count = 0
    for step in range(1, 21):
        info = model.step()
        diloco.inner_step()

        if diloco.should_sync():
            sync_count += 1
            print(f"[COORD] Sync #{sync_count} @ step {step}...")
            new_w = await diloco.sync(model.get_weights())
            model.set_weights(new_w)
            print(f"[COORD] Sync #{sync_count} ✅")

        await asyncio.sleep(0.01)  # Даём воркеру время

    print(f"[COORD] Готово! Синхронизаций: {sync_count}")
    await server.stop()
    return sync_count


async def run_worker():
    """Воркер rank=1"""
    print("[WORKER] Воркер запускается...")
    await asyncio.sleep(0.5)  # Даём координатору время подняться

    conn = await connect_to_coordinator("::1", PORT, my_rank=1)
    print("[WORKER] Подключился к координатору!")

    worker_collective = CollectiveOps(rank=1, world_size=2)
    worker_collective.add_connection(0, conn)

    model = SimpleModel(seed=42)  # Тот же seed = те же начальные веса
    diloco_cfg = DiLoCoConfig(H=5, outer_lr=0.7, outer_momentum=0.9)
    diloco = DiLoCo(diloco_cfg, worker_collective)
    diloco.init(model.get_weights())

    print(f"[WORKER] Начинаем обучение (H={diloco_cfg.H})")

    sync_count = 0
    for step in range(1, 21):
        info = model.step()
        diloco.inner_step()

        if diloco.should_sync():
            sync_count += 1
            print(f"[WORKER] Sync #{sync_count} @ step {step}...")
            new_w = await diloco.sync(model.get_weights())
            model.set_weights(new_w)
            print(f"[WORKER] Sync #{sync_count} ✅")

        await asyncio.sleep(0.01)

    print(f"[WORKER] Готово! Синхронизаций: {sync_count}")
    return sync_count


async def main():
    print("=" * 55)
    print("🌲 grove-p2p distributed test")
    print("   2 узла, DiLoCo H=5, 20 steps")
    print("=" * 55)

    # Запускаем оба в одном event loop
    coord_task = asyncio.create_task(run_coordinator())
    worker_task = asyncio.create_task(run_worker())

    coord_syncs, worker_syncs = await asyncio.gather(coord_task, worker_task)

    print("\n" + "=" * 55)
    print(f"✅ Тест пройден!")
    print(f"   Координатор: {coord_syncs} синхронизаций")
    print(f"   Воркер: {worker_syncs} синхронизаций")
    print("=" * 55)


if __name__ == "__main__":
    asyncio.run(main())
