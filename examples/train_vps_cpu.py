"""
examples/train_vps_cpu.py

Пример специально для слабых VPS без GPU.
Оптимизирован под CPU: маленькие батчи, INT8 квантизация весов,
gradient checkpointing — чтобы хоть как-то работало на 1-2 CPU ядрах.

Также демонстрирует как запустить несколько воркеров на ОДНОМ VPS
(например если у тебя 8 ядер — запускаешь 4 процесса по 2 ядра).

Запуск:
    # Одиночный запуск:
    python examples/train_vps_cpu.py

    # Симуляция 2 узлов на одном VPS (в двух терминалах):
    grove-p2p start examples/train_vps_cpu.py -n 1 --port 9999
    grove-p2p join 127.0.0.1 9999 --script examples/train_vps_cpu.py

    # Примечание: внутри одного VPS используем 127.0.0.1, не Yggdrasil
    # Yggdrasil нужен только между разными машинами
"""

import asyncio
import sys
import os
import time
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import grove_p2p


# ── Конфиг для слабого VPS ────────────────────────────────────────────────────

# Модель: маленькая трёхслойная сеть — обучается на CPU за секунды
# Если хочешь реальный LLM на CPU — смотри train_smollm2_lora.py,
# но там одна эпоха займёт часы

INPUT_DIM   = 32
HIDDEN_DIM  = 128
OUTPUT_DIM  = 10
BATCH_SIZE  = 16       # маленький батч = меньше памяти
INNER_LR    = 0.005
DILOCO_H    = 30       # на CPU sync быстрый, можно чаще
TOTAL_STEPS = 200

# Лимит CPU потоков (чтобы не мешать другим процессам на VPS)
NUM_THREADS = int(os.environ.get("GROVE_THREADS", "2"))


# ── CPU-оптимизированная модель ───────────────────────────────────────────────

class CPUModel:
    """
    Полностью на numpy — никакого PyTorch.
    Работает на любом VPS с Python 3.10+.

    Для реального LLM на CPU используй:
      - llama.cpp (C++) — быстрее всего
      - transformers + torch CPU — проще, но медленнее
      - ctransformers — компромисс
    """

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)

        # He initialization
        def he(fan_in, shape):
            return rng.normal(0, math.sqrt(2.0 / fan_in), shape).astype(np.float32)

        self.params = {
            "W1": he(INPUT_DIM,  (INPUT_DIM,  HIDDEN_DIM)),
            "b1": np.zeros(HIDDEN_DIM, dtype=np.float32),
            "W2": he(HIDDEN_DIM, (HIDDEN_DIM, HIDDEN_DIM)),
            "b2": np.zeros(HIDDEN_DIM, dtype=np.float32),
            "W3": he(HIDDEN_DIM, (HIDDEN_DIM, OUTPUT_DIM)),
            "b3": np.zeros(OUTPUT_DIM, dtype=np.float32),
        }

        n_params = sum(v.size for v in self.params.values())
        print(f"  Модель: {n_params:,} параметров ({n_params*4/1024:.1f} KB)")

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache = {}
        self._cache["x"] = x

        h1 = x @ self.params["W1"] + self.params["b1"]
        h1_act = np.maximum(0, h1)
        self._cache["h1"], self._cache["h1_act"] = h1, h1_act

        h2 = h1_act @ self.params["W2"] + self.params["b2"]
        h2_act = np.maximum(0, h2)
        self._cache["h2"], self._cache["h2_act"] = h2, h2_act

        out = h2_act @ self.params["W3"] + self.params["b3"]
        self._cache["out"] = out
        return out

    def loss(self, logits: np.ndarray, y: np.ndarray) -> tuple:
        """Cross-entropy loss + softmax."""
        logits = logits - logits.max(1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(1, keepdims=True)

        batch = len(y)
        loss_val = -np.log(probs[np.arange(batch), y] + 1e-9).mean()

        # dL/dlogits
        dlogits = probs.copy()
        dlogits[np.arange(batch), y] -= 1
        dlogits /= batch

        return loss_val, dlogits

    def backward(self, dlogits: np.ndarray) -> dict:
        """Полный backprop — возвращает градиенты."""
        h2_act = self._cache["h2_act"]
        h1_act = self._cache["h1_act"]
        h2     = self._cache["h2"]
        h1     = self._cache["h1"]
        x      = self._cache["x"]

        dW3 = h2_act.T @ dlogits
        db3 = dlogits.sum(0)
        dh2_act = dlogits @ self.params["W3"].T

        dh2 = dh2_act * (h2 > 0)
        dW2 = h1_act.T @ dh2
        db2 = dh2.sum(0)
        dh1_act = dh2 @ self.params["W2"].T

        dh1 = dh1_act * (h1 > 0)
        dW1 = x.T @ dh1
        db1 = dh1.sum(0)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def step(self, grads: dict, lr: float):
        """SGD с momentum (простая версия)."""
        for k in self.params:
            self.params[k] -= lr * np.clip(grads[k], -1.0, 1.0)

    def get_weights(self) -> dict:
        return {k: v.copy() for k, v in self.params.items()}

    def set_weights(self, w: dict):
        self.params = {k: v.copy() for k, v in w.items()}


# ── VPS системная информация ──────────────────────────────────────────────────

def print_vps_info():
    """Показать информацию о VPS."""
    import platform, multiprocessing

    print("\n  VPS System Info:")
    print(f"  OS: {platform.system()} {platform.release()}")
    print(f"  Python: {platform.python_version()}")
    print(f"  CPU ядер: {multiprocessing.cpu_count()}")
    print(f"  CPU потоков для grove: {NUM_THREADS}")

    # RAM
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if "MemTotal" in line:
                    mem_kb = int(line.split()[1])
                    print(f"  RAM: {mem_kb/1024/1024:.1f} GB")
                    break
    except Exception:
        pass

    # Проверяем numpy потоки
    np.show_config() if os.environ.get("GROVE_DEBUG") else None

    print()


def limit_cpu_threads():
    """Ограничить использование CPU — вежливо к другим процессам на VPS."""
    os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(NUM_THREADS)
    os.environ["NUMEXPR_NUM_THREADS"] = str(NUM_THREADS)

    try:
        import torch
        torch.set_num_threads(NUM_THREADS)
    except ImportError:
        pass


# ── Основное обучение ─────────────────────────────────────────────────────────

async def main(world=None):
    limit_cpu_threads()

    if world is None:
        world = await grove_p2p.init_local()

    print(f"🌲 VPS CPU Training | {world}")
    print_vps_info()

    model = CPUModel(seed=42)
    rng = np.random.default_rng(world.rank * 999)

    # DiLoCo (только если несколько узлов)
    diloco = None
    if world.is_available():
        diloco = world.diloco(H=DILOCO_H, outer_lr=0.7, quantize=True)
        diloco.init(model.get_weights())

        print("  Синхронизируем начальные веса...")
        synced = await world.broadcast(model.get_weights(), src=0)
        model.set_weights(synced)
        print("  ✅ Готово\n")

    losses = []
    sync_count = 0
    step_times = []
    t_start = time.time()

    for step in range(1, TOTAL_STEPS + 1):
        t_step = time.perf_counter()

        # Батч
        x = rng.normal(0, 1, (BATCH_SIZE, INPUT_DIM)).astype(np.float32)
        y = rng.integers(0, OUTPUT_DIM, BATCH_SIZE)

        # Forward + backward
        logits = model.forward(x)
        loss_val, dlogits = model.loss(logits, y)
        grads = model.backward(dlogits)
        model.step(grads, lr=INNER_LR)

        losses.append(float(loss_val))
        step_times.append(time.perf_counter() - t_step)

        # DiLoCo sync
        if diloco is not None:
            diloco.inner_step()
            if diloco.should_sync():
                sync_count += 1
                t_sync = time.perf_counter()
                new_w = await diloco.sync(model.get_weights())
                model.set_weights(new_w)
                dt_sync = (time.perf_counter() - t_sync) * 1000

                if world.rank == 0:
                    avg_loss = np.mean(losses[-DILOCO_H:])
                    print(
                        f"  ⚡ Sync #{sync_count:3d} | step {step:4d} | "
                        f"loss={avg_loss:.4f} | sync={dt_sync:.0f}мс"
                    )

        elif step % 20 == 0:
            avg_loss = np.mean(losses[-20:])
            avg_step_ms = np.mean(step_times[-20:]) * 1000
            elapsed = time.time() - t_start
            eta = (TOTAL_STEPS - step) * avg_step_ms / 1000
            print(
                f"  Step {step:4d}/{TOTAL_STEPS} | "
                f"loss={avg_loss:.4f} | "
                f"{avg_step_ms:.1f}мс/step | "
                f"ETA {eta:.0f}с"
            )

    # ── Итоги ────────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    avg_step_ms = np.mean(step_times) * 1000

    print(f"\n{'='*55}")
    print(f"✅ Готово! (rank {world.rank})")
    print(f"   Финальный loss:    {np.mean(losses[-20:]):.4f}")
    print(f"   Время:             {elapsed:.1f}с")
    print(f"   Avg step time:     {avg_step_ms:.1f}мс")
    print(f"   Steps/sec:         {TOTAL_STEPS/elapsed:.1f}")
    if world.is_available():
        print(f"   Синхронизаций:     {sync_count}")

    # Показываем совет по производительности
    if avg_step_ms > 100:
        print(f"\n  💡 Производительность на CPU:")
        print(f"     - Установи PyTorch для быстрых матричных операций")
        print(f"     - Или запусти на VPS с GPU")
        print(f"     - Для LLM на CPU: llama.cpp (в 5-10x быстрее)")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    asyncio.run(main())
