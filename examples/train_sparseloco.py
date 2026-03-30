"""
examples/train_sparseloco.py

Пример с SparseLoCo — передаём только top-K% градиентов.
Подходит когда канал медленный или узлов много.

Запуск:
    grove-p2p start examples/train_sparseloco.py -n 1
    grove-p2p join 200:cafe::1 9999
"""

import asyncio
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import grove_p2p


class TwoLayerNet:
    """Чуть большая сеть чем в train_diloco.py — чтобы компрессия была заметнее."""

    def __init__(self, input_dim=128, hidden=512, output_dim=32, seed=0):
        rng = np.random.default_rng(seed)
        scale = lambda fan_in: np.sqrt(2.0 / fan_in)
        self.params = {
            "W1": rng.normal(0, scale(input_dim),  (input_dim, hidden)).astype(np.float32),
            "b1": np.zeros(hidden, dtype=np.float32),
            "W2": rng.normal(0, scale(hidden),     (hidden, hidden)).astype(np.float32),
            "b2": np.zeros(hidden, dtype=np.float32),
            "W3": rng.normal(0, scale(hidden),     (hidden, output_dim)).astype(np.float32),
            "b3": np.zeros(output_dim, dtype=np.float32),
        }
        total = sum(v.size for v in self.params.values())
        print(f"Модель: {total:,} параметров ({total*4/1024:.1f} KB)")

    def forward(self, x):
        h = np.maximum(0, x @ self.params["W1"] + self.params["b1"])
        h = np.maximum(0, h @ self.params["W2"] + self.params["b2"])
        return h @ self.params["W3"] + self.params["b3"]

    def loss_and_grad(self, x, y):
        batch = x.shape[0]

        h1_pre = x @ self.params["W1"] + self.params["b1"]
        h1 = np.maximum(0, h1_pre)
        h2_pre = h1 @ self.params["W2"] + self.params["b2"]
        h2 = np.maximum(0, h2_pre)
        logits = h2 @ self.params["W3"] + self.params["b3"]

        # MSE loss (проще для демо)
        y_onehot = np.zeros_like(logits)
        y_onehot[np.arange(batch), y % logits.shape[1]] = 1.0
        diff = logits - y_onehot
        loss = np.mean(diff ** 2)

        dlogits = 2 * diff / batch
        dW3 = h2.T @ dlogits
        db3 = dlogits.sum(0)
        dh2 = dlogits @ self.params["W3"].T * (h2_pre > 0)
        dW2 = h1.T @ dh2
        db2 = dh2.sum(0)
        dh1 = dh2 @ self.params["W2"].T * (h1_pre > 0)
        dW1 = x.T @ dh1
        db1 = dh1.sum(0)

        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def apply_grads(self, grads, lr=0.005):
        for k in self.params:
            self.params[k] -= lr * grads[k]

    def get_weights(self): return {k: v.copy() for k, v in self.params.items()}
    def set_weights(self, w): self.params = {k: v.copy() for k, v in w.items()}


async def main(world=None):
    if world is None:
        world = await grove_p2p.init_local()

    print(f"\n🌲 SparseLoCo example | {world}\n")

    model = TwoLayerNet(seed=42)
    total_params = sum(v.size for v in model.params.values())

    if world.is_available():
        # SparseLoCo: топ-1.5% значений per chunk
        sloco = world.sparseloco(
            H=30,       # Часто синхронизируемся, но данных мало
            topk=64,    # 64 значения из каждых 4096 = 1.5%
            chunk=4096,
            outer_lr=1.0,
        )
        sloco.init(model.get_weights())

        synced = await world.broadcast(model.get_weights(), src=0)
        model.set_weights(synced)

        # Считаем сколько байт экономим
        sparse_ratio = sloco.config.topk / sloco.config.chunk
        dense_bytes = total_params * 4
        sparse_bytes = int(dense_bytes * sparse_ratio)
        print(f"Компрессия: {dense_bytes/1024:.1f} KB → {sparse_bytes/1024:.1f} KB "
              f"({sparse_ratio*100:.1f}%) per sync\n")

    rng = np.random.default_rng(world.rank * 100)
    losses = []
    sync_count = 0
    total_sync_ms = 0.0

    for step in range(1, 301):
        x = rng.normal(0, 1, (64, 128)).astype(np.float32)
        y = rng.integers(0, 32, 64)

        loss, grads = model.loss_and_grad(x, y)
        model.apply_grads(grads, lr=0.005)
        losses.append(float(loss))

        if world.is_available():
            sloco.inner_step()
            if sloco.should_sync():
                sync_count += 1
                t0 = asyncio.get_event_loop().time()
                new_w = await sloco.sync(model.get_weights())
                model.set_weights(new_w)
                dt_ms = (asyncio.get_event_loop().time() - t0) * 1000
                total_sync_ms += dt_ms

                avg_loss = np.mean(losses[-sloco.config.H:])
                print(f"  [rank {world.rank}] Sync #{sync_count:3d} | "
                      f"step={step:4d} | loss={avg_loss:.4f} | "
                      f"sync={dt_ms:.0f}мс")
        else:
            if step % 30 == 0:
                print(f"  Step {step:4d} | loss={np.mean(losses[-30:]):.4f}")

    print(f"\n{'='*55}")
    print(f"✅ Готово!")
    print(f"   Финальный loss: {np.mean(losses[-30:]):.4f}")
    if world.is_available():
        avg_sync = total_sync_ms / max(sync_count, 1)
        print(f"   Синхронизаций: {sync_count}, среднее время: {avg_sync:.0f}мс")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    asyncio.run(main())
