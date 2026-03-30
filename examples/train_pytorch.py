"""
examples/train_pytorch.py

Интеграция с PyTorch. Используем grove-p2p для синхронизации
вместо стандартного DistributedDataParallel.

Преимущества перед DDP:
  - Работает через Yggdrasil (интернет, не только локалка)
  - Анонимное обнаружение через I2P
  - DiLoCo: меньше синхронизаций → меньше overhead

Требует: pip install torch

Запуск:
    grove-p2p start examples/train_pytorch.py -n 1
    grove-p2p join 200:cafe::1 9999
"""

import asyncio
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import grove_p2p
from grove_p2p.algorithms.diloco import pytorch_to_numpy, numpy_to_pytorch


# ─── Модель ──────────────────────────────────────────────────────────────────

def build_model(input_dim=64, hidden=256, output_dim=10):
    return nn.Sequential(
        nn.Linear(input_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, output_dim),
    )


# ─── Numpy-fallback (если torch не установлен) ────────────────────────────────

class FallbackModel:
    """Простая замена если torch не установлен."""
    def __init__(self):
        rng = np.random.default_rng(42)
        self.params = {
            "fc1.weight": rng.normal(0, 0.1, (256, 64)).astype(np.float32),
            "fc1.bias":   np.zeros(256, dtype=np.float32),
            "fc2.weight": rng.normal(0, 0.1, (256, 256)).astype(np.float32),
            "fc2.bias":   np.zeros(256, dtype=np.float32),
            "fc3.weight": rng.normal(0, 0.1, (10, 256)).astype(np.float32),
            "fc3.bias":   np.zeros(10, dtype=np.float32),
        }

    def forward_loss(self, x, y):
        h = np.maximum(0, x @ self.params["fc1.weight"].T + self.params["fc1.bias"])
        h = np.maximum(0, h @ self.params["fc2.weight"].T + self.params["fc2.bias"])
        logits = h @ self.params["fc3.weight"].T + self.params["fc3.bias"]
        logits -= logits.max(1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-9).mean()
        return float(loss)

    def random_step(self, lr=0.01):
        rng = np.random.default_rng()
        for k in self.params:
            self.params[k] -= lr * rng.normal(0, 0.001, self.params[k].shape).astype(np.float32)

    def get_weights(self): return {k: v.copy() for k, v in self.params.items()}
    def set_weights(self, w): self.params = {k: v.copy() for k, v in w.items()}


# ─── Training loop с PyTorch ──────────────────────────────────────────────────

async def train_with_torch(world, steps=500):
    model = build_model()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    # DiLoCo поверх PyTorch весов
    diloco = world.diloco(H=50, outer_lr=0.7, quantize=True)

    # Конвертируем PyTorch state_dict → numpy для DiLoCo
    diloco.init(pytorch_to_numpy(model.state_dict()))

    if world.is_available():
        # Синхронизируем начальные веса через world
        init_numpy = await world.broadcast(
            pytorch_to_numpy(model.state_dict()), src=0
        )
        model.load_state_dict(numpy_to_pytorch(init_numpy))
        print("✅ Начальные веса синхронизированы\n")

    rng = np.random.default_rng(world.rank * 1337)
    losses = []

    for step in range(1, steps + 1):
        # Синтетические данные (замени на DataLoader)
        x = torch.from_numpy(rng.normal(0, 1, (32, 64)).astype(np.float32))
        y = torch.from_numpy(rng.integers(0, 10, 32).astype(np.int64))

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if world.is_available():
            diloco.inner_step()

            if diloco.should_sync():
                # Конвертируем PyTorch → numpy → sync → numpy → PyTorch
                current_numpy = pytorch_to_numpy(model.state_dict())
                new_numpy = await diloco.sync(current_numpy)
                model.load_state_dict(numpy_to_pytorch(new_numpy))

                if step % 100 == 0:
                    avg = np.mean(losses[-50:])
                    print(f"  [rank {world.rank}] step={step} loss={avg:.4f}")
        else:
            if step % 50 == 0:
                print(f"  Step {step:4d} | loss={np.mean(losses[-50:]):.4f}")

    print(f"\n✅ PyTorch training done! Final loss: {np.mean(losses[-50:]):.4f}")


# ─── Training loop без PyTorch (fallback) ────────────────────────────────────

async def train_without_torch(world, steps=500):
    print("⚠️  PyTorch не найден, используем numpy fallback\n")
    model = FallbackModel()

    diloco = world.diloco(H=50, outer_lr=0.7, quantize=True)
    diloco.init(model.get_weights())

    if world.is_available():
        synced = await world.broadcast(model.get_weights(), src=0)
        model.set_weights(synced)

    rng = np.random.default_rng(world.rank)
    losses = []

    for step in range(1, steps + 1):
        x = rng.normal(0, 1, (32, 64)).astype(np.float32)
        y = rng.integers(0, 10, 32)

        loss = model.forward_loss(x, y)
        model.random_step()
        losses.append(loss)

        if world.is_available():
            diloco.inner_step()
            if diloco.should_sync():
                new_w = await diloco.sync(model.get_weights())
                model.set_weights(new_w)

        if step % 100 == 0:
            print(f"  [rank {world.rank}] step={step} | loss={np.mean(losses[-50:]):.4f}")

    print(f"\n✅ Done! Final loss: {np.mean(losses[-50:]):.4f}")


# ─── Main ─────────────────────────────────────────────────────────────────────

async def main(world=None):
    if world is None:
        world = await grove_p2p.init_local()

    print(f"🌲 PyTorch + grove-p2p | {world}")
    print(f"   PyTorch: {'✅' if HAS_TORCH else '❌ не установлен'}\n")

    if HAS_TORCH:
        await train_with_torch(world, steps=500)
    else:
        await train_without_torch(world, steps=500)


if __name__ == "__main__":
    asyncio.run(main())
