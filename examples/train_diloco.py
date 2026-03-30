"""
examples/train_diloco.py

Пример тренировочного скрипта с DiLoCo синхронизацией.

Запуск:
    # Машина A (координатор):
    grove-p2p start examples/train_diloco.py -n 1

    # Машина B (воркер):
    grove-p2p join 200:cafe::1 9999

    # Один компьютер (тест):
    grove-p2p run examples/train_diloco.py
"""

import asyncio
import numpy as np
import sys
import os

# Добавляем путь к grove_p2p
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import grove_p2p


# ─── Простая MLP модель (pure numpy, без зависимостей) ───────────────────────

class SimpleModel:
    """
    Маленькая нейросеть: Linear(64→128) → ReLU → Linear(128→64) → ReLU → Linear(64→10)
    Написана на чистом numpy для демонстрации.
    """

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, 0.1, (64, 128)).astype(np.float32),
            "b1": np.zeros(128, dtype=np.float32),
            "W2": rng.normal(0, 0.1, (128, 64)).astype(np.float32),
            "b2": np.zeros(64, dtype=np.float32),
            "W3": rng.normal(0, 0.1, (64, 10)).astype(np.float32),
            "b3": np.zeros(10, dtype=np.float32),
        }

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (batch, 64) → logits: (batch, 10)"""
        h1 = np.maximum(0, x @ self.params["W1"] + self.params["b1"])
        h2 = np.maximum(0, h1 @ self.params["W2"] + self.params["b2"])
        return h2 @ self.params["W3"] + self.params["b3"]

    def loss_and_grad(self, x: np.ndarray, y: np.ndarray) -> tuple:
        """
        Cross-entropy loss + backprop.
        x: (batch, 64), y: (batch,) int labels
        Returns: (loss_scalar, grads_dict)
        """
        batch_size = x.shape[0]

        # Forward
        h1_pre = x @ self.params["W1"] + self.params["b1"]
        h1 = np.maximum(0, h1_pre)
        h2_pre = h1 @ self.params["W2"] + self.params["b2"]
        h2 = np.maximum(0, h2_pre)
        logits = h2 @ self.params["W3"] + self.params["b3"]

        # Softmax + cross-entropy
        logits_shifted = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits_shifted)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        loss = -np.log(probs[np.arange(batch_size), y] + 1e-9).mean()

        # Backward
        dlogits = probs.copy()
        dlogits[np.arange(batch_size), y] -= 1
        dlogits /= batch_size

        dW3 = h2.T @ dlogits
        db3 = dlogits.sum(axis=0)
        dh2 = dlogits @ self.params["W3"].T

        dh2_pre = dh2 * (h2_pre > 0)
        dW2 = h1.T @ dh2_pre
        db2 = dh2_pre.sum(axis=0)
        dh1 = dh2_pre @ self.params["W2"].T

        dh1_pre = dh1 * (h1_pre > 0)
        dW1 = x.T @ dh1_pre
        db1 = dh1_pre.sum(axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        return loss, grads

    def apply_grads(self, grads: dict, lr: float = 0.01):
        """SGD шаг."""
        for key in self.params:
            self.params[key] -= lr * grads[key]

    def get_weights(self) -> dict:
        return {k: v.copy() for k, v in self.params.items()}

    def set_weights(self, weights: dict):
        self.params = {k: v.copy() for k, v in weights.items()}


# ─── Синтетический датасет ────────────────────────────────────────────────────

def make_batch(batch_size: int = 32, rank: int = 0) -> tuple:
    """
    Генерируем синтетические данные.
    Разные rank'и получают разные данные (как в реальном distributed training).
    """
    rng = np.random.default_rng(int(asyncio.get_event_loop().time() * 1000) + rank)
    x = rng.normal(0, 1, (batch_size, 64)).astype(np.float32)
    y = rng.integers(0, 10, batch_size)
    return x, y


# ─── Основной тренировочный скрипт ───────────────────────────────────────────

async def main(world=None):
    """
    Главная функция. Принимает world от grove-p2p CLI,
    или создаёт локальный world если запущена напрямую.
    """

    # Если запущено напрямую (python train_diloco.py) — создаём локальный world
    if world is None:
        world = await grove_p2p.init_local()

    print(f"🌲 Запуск обучения: {world}")
    print(f"   Rank: {world.rank} / {world.world_size - 1}")
    print(f"   Distributed: {world.is_available()}\n")

    # Создаём модель
    # Все узлы начинают с одинаковых весов (seed=42)
    model = SimpleModel(seed=42)

    # DiLoCo или обычный режим
    if world.is_available():
        diloco = world.diloco(
            H=50,           # Каждые 50 inner steps — синхронизация
            outer_lr=0.7,
            quantize=True,  # 4-bit квантизация pseudo-gradients
        )
        diloco.init(model.get_weights())

        # Синхронизируем начальные веса (убеждаемся что все стартуют одинаково)
        print("Синхронизируем начальные веса...")
        synced_weights = await world.broadcast(model.get_weights(), src=0)
        model.set_weights(synced_weights)
        print("✅ Начальные веса синхронизированы\n")

    # Обучение
    total_steps = 500
    log_every = 20
    inner_lr = 0.01
    batch_size = 32

    losses = []
    sync_count = 0

    for step in range(1, total_steps + 1):
        x, y = make_batch(batch_size, rank=world.rank)
        loss, grads = model.loss_and_grad(x, y)
        model.apply_grads(grads, lr=inner_lr)
        losses.append(float(loss))

        if world.is_available():
            diloco.inner_step()

            if diloco.should_sync():
                sync_count += 1
                t0 = asyncio.get_event_loop().time()

                new_weights = await diloco.sync(model.get_weights())
                model.set_weights(new_weights)

                sync_time = asyncio.get_event_loop().time() - t0
                avg_loss = np.mean(losses[-diloco.config.H:])

                print(
                    f"  ⚡ Sync #{sync_count} @ step {step} | "
                    f"loss={avg_loss:.4f} | "
                    f"sync_time={sync_time*1000:.0f}мс"
                )

        elif step % log_every == 0:
            avg_loss = np.mean(losses[-log_every:])
            print(f"  Step {step:4d}/{total_steps} | loss={avg_loss:.4f}")

    # Финальная статистика
    final_loss = np.mean(losses[-50:])
    print(f"\n{'='*50}")
    print(f"✅ Обучение завершено!")
    print(f"   Финальный loss (avg last 50): {final_loss:.4f}")
    if world.is_available():
        print(f"   Синхронизаций: {sync_count}")
        print(f"   Суммарно inner steps: {total_steps}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    # Прямой запуск для тестирования
    asyncio.run(main())
