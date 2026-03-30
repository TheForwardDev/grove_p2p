"""
examples/benchmark.py

Бенчмарк: сравниваем скорость одного узла vs кластера.
Запускается на ОДНОЙ машине — симулирует два узла через asyncio.

Показывает:
  - Время per step (inner loop overhead)
  - Время sync (сколько стоит синхронизация)
  - Эффективность: насколько быстрее сходится loss при синхронизации

Запуск:
    python examples/benchmark.py
"""

import asyncio
import sys, os, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grove_p2p.transport.yggdrasil import YggdrasilServer, connect_to_coordinator
from grove_p2p.collective.ops import CollectiveOps
from grove_p2p.algorithms.diloco import DiLoCo, DiLoCoConfig, SparseLoCo, SparseLoCoConfig

PORT = 29997

# ─── Модель ──────────────────────────────────────────────────────────────────

class BenchModel:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, 0.05, (64, 256)).astype(np.float32),
            "b1": np.zeros(256, dtype=np.float32),
            "W2": rng.normal(0, 0.05, (256, 64)).astype(np.float32),
            "b2": np.zeros(64, dtype=np.float32),
        }

    def step(self, x, y, lr=0.01):
        h = np.maximum(0, x @ self.params["W1"] + self.params["b1"])
        out = h @ self.params["W2"] + self.params["b2"]
        diff = out - y
        loss = np.mean(diff ** 2)

        dout = 2 * diff / x.shape[0]
        dW2 = h.T @ dout
        db2 = dout.sum(0)
        dh = (dout @ self.params["W2"].T) * (h > 0)
        dW1 = x.T @ dh
        db1 = dh.sum(0)

        self.params["W1"] -= lr * dW1
        self.params["b1"] -= lr * db1
        self.params["W2"] -= lr * dW2
        self.params["b2"] -= lr * db2
        return float(loss)

    def get_weights(self): return {k: v.copy() for k, v in self.params.items()}
    def set_weights(self, w): self.params = {k: v.copy() for k, v in w.items()}


def make_dataset(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 64)).astype(np.float32)
    # Истинная функция: y = ReLU(X @ W_true)
    W_true = rng.normal(0, 0.1, (64, 64)).astype(np.float32)
    Y = np.maximum(0, X @ W_true)
    return X, Y


# ─── Бенчмарки ───────────────────────────────────────────────────────────────

def bench_single(steps=300, batch=32):
    """Один узел, никакой синхронизации."""
    X, Y = make_dataset(seed=0)
    model = BenchModel(seed=42)
    rng = np.random.default_rng(0)

    losses = []
    t0 = time.perf_counter()

    for step in range(steps):
        idx = rng.integers(0, len(X), batch)
        loss = model.step(X[idx], Y[idx])
        losses.append(loss)

    elapsed = time.perf_counter() - t0
    return {
        "losses": losses,
        "time_s": elapsed,
        "steps_per_s": steps / elapsed,
        "final_loss": np.mean(losses[-50:]),
    }


async def bench_distributed_diloco(H=50, steps=300, batch=32):
    """Два узла с DiLoCo."""
    coord_ready = asyncio.Event()
    worker_done = asyncio.Event()
    results = {}

    X, Y = make_dataset(seed=0)

    async def run_coordinator():
        collective = CollectiveOps(rank=0, world_size=2)
        worker_ev = asyncio.Event()

        async def on_worker(conn):
            collective.add_connection(conn.peer_rank, conn)
            worker_ev.set()

        server = YggdrasilServer(port=PORT, on_connect=on_worker, host="::1")
        await server.start()
        coord_ready.set()
        await asyncio.wait_for(worker_ev.wait(), timeout=10)

        model = BenchModel(seed=42)
        cfg = DiLoCoConfig(H=H, outer_lr=0.7)
        diloco = DiLoCo(cfg, collective)
        diloco.init(model.get_weights())

        rng = np.random.default_rng(0)
        losses = []
        sync_times = []
        t0 = time.perf_counter()

        for step in range(steps):
            idx = rng.integers(0, len(X), batch)
            loss = model.step(X[idx], Y[idx])
            losses.append(loss)
            diloco.inner_step()

            if diloco.should_sync():
                ts = time.perf_counter()
                new_w = await diloco.sync(model.get_weights())
                model.set_weights(new_w)
                sync_times.append((time.perf_counter() - ts) * 1000)

        elapsed = time.perf_counter() - t0
        results["coord"] = {
            "losses": losses,
            "time_s": elapsed,
            "steps_per_s": steps / elapsed,
            "final_loss": np.mean(losses[-50:]),
            "sync_count": len(sync_times),
            "avg_sync_ms": np.mean(sync_times) if sync_times else 0,
        }
        await server.stop()

    async def run_worker():
        await coord_ready.wait()
        await asyncio.sleep(0.2)
        conn = await connect_to_coordinator("::1", PORT, my_rank=1, timeout=10)

        collective = CollectiveOps(rank=1, world_size=2)
        collective.add_connection(0, conn)

        model = BenchModel(seed=42)
        cfg = DiLoCoConfig(H=H, outer_lr=0.7)
        diloco = DiLoCo(cfg, collective)
        diloco.init(model.get_weights())

        # Воркер использует данные с другим seed — разные батчи
        rng = np.random.default_rng(999)
        X_w, Y_w = make_dataset(seed=999)
        losses = []

        for step in range(steps):
            idx = rng.integers(0, len(X_w), batch)
            loss = model.step(X_w[idx], Y_w[idx])
            losses.append(loss)
            diloco.inner_step()

            if diloco.should_sync():
                new_w = await diloco.sync(model.get_weights())
                model.set_weights(new_w)

        results["worker"] = {"final_loss": np.mean(losses[-50:])}
        worker_done.set()

    t = asyncio.create_task(run_coordinator())
    w = asyncio.create_task(run_worker())
    await asyncio.gather(t, w)
    return results


# ─── Печать результатов ───────────────────────────────────────────────────────

def print_results(single, dist):
    print("\n" + "=" * 60)
    print("📊 РЕЗУЛЬТАТЫ БЕНЧМАРКА")
    print("=" * 60)

    print(f"\n{'Метрика':<35} {'Single':>10} {'DiLoCo':>10}")
    print("-" * 57)
    print(f"{'Финальный loss (avg last 50)':<35} "
          f"{single['final_loss']:>10.4f} "
          f"{dist['coord']['final_loss']:>10.4f}")
    print(f"{'Время обучения (сек)':<35} "
          f"{single['time_s']:>10.2f} "
          f"{dist['coord']['time_s']:>10.2f}")
    print(f"{'Steps per second':<35} "
          f"{single['steps_per_s']:>10.1f} "
          f"{dist['coord']['steps_per_s']:>10.1f}")
    print(f"{'Синхронизаций':<35} "
          f"{'—':>10} "
          f"{dist['coord']['sync_count']:>10}")
    print(f"{'Avg sync time (мс)':<35} "
          f"{'—':>10} "
          f"{dist['coord']['avg_sync_ms']:>10.2f}")

    speedup = single["final_loss"] / max(dist["coord"]["final_loss"], 1e-9)
    overhead = (dist["coord"]["time_s"] / single["time_s"] - 1) * 100
    print(f"\n{'Loss improvement (1=same):':<35} {speedup:>10.3f}x")
    print(f"{'Overhead от sync:':<35} {overhead:>+10.1f}%")

    print("\n💡 Интерпретация:")
    if dist["coord"]["avg_sync_ms"] < 5:
        print("   ✅ Синхронизация через localhost быстрая (<5мс)")
        print("   ℹ️  В реальном Yggdrasil ожидай +20–80мс per sync")
    print(f"   ℹ️  Overhead {overhead:+.1f}% — это цена синхронизации")
    print(f"   ℹ️  В реальности 2+ узла с разными данными дают")
    print(f"       лучшую генерализацию, не только скорость")
    print("=" * 60)


async def main():
    print("=" * 60)
    print("🌲 grove-p2p benchmark")
    print("   300 steps, batch=32, DiLoCo H=50")
    print("   Симуляция 2 узлов через localhost (::1)")
    print("=" * 60)

    print("\n[1/2] Single node...")
    single = bench_single(steps=300)
    print(f"      Done: loss={single['final_loss']:.4f}, "
          f"time={single['time_s']:.2f}s")

    print("\n[2/2] Distributed (DiLoCo, 2 nodes, H=50)...")
    dist = await bench_distributed_diloco(H=50, steps=300)
    print(f"      Done: loss={dist['coord']['final_loss']:.4f}, "
          f"time={dist['coord']['time_s']:.2f}s, "
          f"syncs={dist['coord']['sync_count']}")

    print_results(single, dist)


if __name__ == "__main__":
    asyncio.run(main())
