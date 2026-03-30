"""
examples/train_multinode.py

Пример с 3+ узлами. Демонстрирует масштабирование.

Запуск (3 машины):
    # Машина 1 (координатор):
    grove-p2p start examples/train_multinode.py -n 2

    # Машина 2:
    grove-p2p join 200:cafe::1 9999

    # Машина 3:
    grove-p2p join 200:cafe::1 9999

Локальный тест (все 3 узла в одном процессе):
    python examples/train_multinode.py --local-sim 3
"""

import asyncio
import sys, os, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import grove_p2p
from grove_p2p.transport.yggdrasil import YggdrasilServer, connect_to_coordinator
from grove_p2p.collective.ops import CollectiveOps
from grove_p2p.algorithms.diloco import DiLoCo, DiLoCoConfig

PORT = 29996


# ─── Модель (та же что в train_diloco.py) ────────────────────────────────────

class SimpleModel:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, 0.1, (32, 64)).astype(np.float32),
            "b1": np.zeros(64, dtype=np.float32),
            "W2": rng.normal(0, 0.1, (64, 10)).astype(np.float32),
            "b2": np.zeros(10, dtype=np.float32),
        }

    def loss_and_grad(self, x, y):
        batch = x.shape[0]
        h = np.maximum(0, x @ self.params["W1"] + self.params["b1"])
        logits = h @ self.params["W2"] + self.params["b2"]
        logits -= logits.max(1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(1, keepdims=True)
        loss = -np.log(probs[np.arange(batch), y] + 1e-9).mean()

        dlogits = probs.copy()
        dlogits[np.arange(batch), y] -= 1
        dlogits /= batch
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(0)
        dh = (dlogits @ self.params["W2"].T) * (h > 0)
        dW1 = x.T @ dh
        db1 = dh.sum(0)

        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def apply_grads(self, g, lr=0.01):
        for k in self.params:
            self.params[k] -= lr * g[k]

    def get_weights(self): return {k: v.copy() for k, v in self.params.items()}
    def set_weights(self, w): self.params = {k: v.copy() for k, v in w.items()}


# ─── Обучение одного узла ─────────────────────────────────────────────────────

async def train_node(rank: int, world_size: int, collective: CollectiveOps, steps=200):
    model = SimpleModel(seed=42)  # все узлы стартуют с одинаковых весов

    cfg = DiLoCoConfig(H=20, outer_lr=0.7, outer_momentum=0.9)
    diloco = DiLoCo(cfg, collective)
    diloco.init(model.get_weights())

    rng = np.random.default_rng(rank * 7919)  # каждый узел — свои данные
    losses = []
    sync_count = 0
    prefix = f"[rank {rank}]"

    print(f"{prefix} Начинаем обучение | world_size={world_size} | H={cfg.H}")

    for step in range(1, steps + 1):
        x = rng.normal(0, 1, (32, 32)).astype(np.float32)
        y = rng.integers(0, 10, 32)
        loss, grads = model.loss_and_grad(x, y)
        model.apply_grads(grads)
        losses.append(float(loss))
        diloco.inner_step()

        if diloco.should_sync():
            sync_count += 1
            t0 = asyncio.get_event_loop().time()
            new_w = await diloco.sync(model.get_weights())
            model.set_weights(new_w)
            dt = (asyncio.get_event_loop().time() - t0) * 1000

            if rank == 0:  # только координатор печатает общий прогресс
                avg = np.mean(losses[-cfg.H:])
                print(f"  Sync #{sync_count:2d} @ step {step:4d} | "
                      f"loss={avg:.4f} | nodes={world_size} | sync={dt:.0f}мс")

    final = np.mean(losses[-20:])
    print(f"{prefix} Готово! loss={final:.4f}, syncs={sync_count}")
    return final


# ─── Local simulation: N узлов в одном процессе ───────────────────────────────

async def local_sim(n_nodes: int, steps=200):
    """Запустить N узлов внутри одного asyncio event loop для тестирования."""
    print(f"\n{'='*60}")
    print(f"🌲 grove-p2p multinode sim: {n_nodes} узлов")
    print(f"   Steps={steps}, DiLoCo H=20")
    print(f"{'='*60}\n")

    # Создаём коллективы
    all_collectives = {r: CollectiveOps(rank=r, world_size=n_nodes) for r in range(n_nodes)}

    # Поднимаем сервер для координатора
    connections_got = {r: asyncio.Event() for r in range(1, n_nodes)}
    worker_conns = {}

    async def on_worker(conn):
        worker_conns[conn.peer_rank] = conn
        all_collectives[0].add_connection(conn.peer_rank, conn)
        connections_got[conn.peer_rank].set()

    server = YggdrasilServer(port=PORT, on_connect=on_worker, host="::1")
    await server.start()

    # Подключаем воркеров
    worker_tasks = []
    for rank in range(1, n_nodes):
        async def connect_worker(r=rank):
            await asyncio.sleep(0.1 * r)
            conn = await connect_to_coordinator("::1", PORT, my_rank=r, timeout=10)
            all_collectives[r].add_connection(0, conn)
            # Воркер также нужен координатору — ждём
            await connections_got[r].wait()
        worker_tasks.append(asyncio.create_task(connect_worker()))

    await asyncio.gather(*worker_tasks)

    # Небольшая пауза для стабилизации
    await asyncio.sleep(0.3)

    print(f"✅ Все {n_nodes} узла подключились\n")

    # Запускаем обучение на всех узлах параллельно
    train_tasks = [
        asyncio.create_task(train_node(r, n_nodes, all_collectives[r], steps))
        for r in range(n_nodes)
    ]

    final_losses = await asyncio.gather(*train_tasks)

    print(f"\n{'='*60}")
    print(f"✅ Обучение завершено!")
    print(f"   Финальный loss по узлам: {[f'{l:.4f}' for l in final_losses]}")
    print(f"   Среднее: {np.mean(final_losses):.4f}")
    print(f"{'='*60}")

    await server.stop()


# ─── Entry point ──────────────────────────────────────────────────────────────

async def main(world=None):
    # Если вызван через grove-p2p CLI
    if world is not None:
        await train_node(world.rank, world.world_size, world._collective)
        return

    # Если вызван напрямую — локальная симуляция
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-sim", type=int, default=3,
                        metavar="N", help="Симулировать N узлов локально")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    await local_sim(n_nodes=args.local_sim, steps=args.steps)


if __name__ == "__main__":
    asyncio.run(main())
