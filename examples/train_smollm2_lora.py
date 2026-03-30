"""
examples/train_smollm2_lora.py

LoRA fine-tuning SmolLM2-135M-Instruct через grove-p2p.
Аналог того что делает разработчик grove на MacBook через MLX,
но для Linux/VPS с PyTorch + HuggingFace PEFT.

Работает на:
  - VPS с GPU (CUDA) — быстро
  - VPS без GPU (CPU) — медленно, но работает
  - Локальная машина с NVIDIA — оптимально

Запуск:
    # Один узел:
    python examples/train_smollm2_lora.py

    # Координатор (ждёт 1 воркера):
    grove-p2p start examples/train_smollm2_lora.py -n 1

    # Воркер:
    grove-p2p join 200:cafe::1 9999 --script examples/train_smollm2_lora.py

Зависимости:
    pip install torch transformers peft accelerate datasets sentencepiece
"""

import asyncio
import sys
import os
import time
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger("grove_p2p.examples.smollm2")

# ── Проверяем зависимости ─────────────────────────────────────────────────────
try:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model, LoraConfig, TaskType
    HAS_DEPS = True
except ImportError as e:
    HAS_DEPS = False
    MISSING = str(e)

import numpy as np
import grove_p2p
from grove_p2p.algorithms.diloco import pytorch_to_numpy, numpy_to_pytorch


# ── Конфиг ────────────────────────────────────────────────────────────────────

MODEL_NAME   = "HuggingFaceTB/SmolLM2-135M-Instruct"
LORA_RANK    = 8
LORA_LAYERS  = 4          # Сколько последних слоёв LoRA-изируем
MAX_LENGTH   = 128        # Обрезаем последовательности (экономим память)
BATCH_SIZE   = 4
INNER_LR     = 2e-4
DILOCO_H     = 100        # Синхронизация каждые H шагов
DILOCO_LR    = 0.3
TOTAL_STEPS  = 300
LOG_EVERY    = 10


# ── Датасет: таблица сложения (как у разработчика grove) ─────────────────────

def make_addition_dataset(rank: int = 0, world_size: int = 1) -> list:
    """
    Генерируем все пары a+b (1..99 × 1..99).
    Каждый узел берёт свой шард: rank, rank+world_size, rank+2*world_size, ...
    """
    import random
    data = []
    for a in range(1, 100):
        for b in range(1, 100):
            data.append(
                f"<|im_start|>user\nWhat is {a} + {b}?<|im_end|>\n"
                f"<|im_start|>assistant\n{a + b}<|im_end|>"
            )

    random.seed(rank + 42)
    random.shuffle(data)

    # Шард для этого узла
    my_data = data[rank::world_size]
    return my_data


# ── Модель с LoRA ─────────────────────────────────────────────────────────────

def load_model_with_lora(device: str):
    """
    Загружаем SmolLM2-135M-Instruct и добавляем LoRA адаптеры.
    """
    print(f"  Загружаем {MODEL_NAME}...")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Загружаем модель
    load_kwargs = {"torch_dtype": torch.float32}
    if device == "cuda":
        load_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **load_kwargs)
    model = model.to(device)

    print(f"  Модель загружена за {time.time()-t0:.1f}с "
          f"({sum(p.numel() for p in model.parameters())/1e6:.1f}M параметров)")

    # LoRA конфиг — применяем к attention слоям
    # SmolLM2 использует LlamaAttention → target_modules: q_proj, v_proj
    n_layers = model.config.num_hidden_layers
    target_layers = list(range(n_layers - LORA_LAYERS, n_layers))  # последние LORA_LAYERS слоёв

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_RANK * 2,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=target_layers,
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  LoRA: {trainable:,} обучаемых параметров "
          f"({trainable/total*100:.2f}% от {total/1e6:.1f}M)")

    return model, tokenizer


def get_lora_weights(model) -> dict:
    """Извлечь только LoRA веса (маленькие, их и синхронизируем)."""
    return {
        name: param.detach().cpu().float().numpy()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def set_lora_weights(model, weights: dict):
    """Загрузить LoRA веса обратно в модель."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad and name in weights:
                param.copy_(torch.from_numpy(weights[name]).to(param.dtype))


# ── Training step ─────────────────────────────────────────────────────────────

def train_step(model, tokenizer, batch: list, device: str) -> float:
    """
    Один шаг обучения на батче текстов.
    Возвращает значение loss.
    """
    # Токенизируем
    encoded = tokenizer(
        batch,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    # Causal LM: предсказываем следующий токен
    # Labels = input_ids со сдвигом (модель делает это сама)
    labels = input_ids.clone()
    # Padding токены не считаем в loss
    labels[labels == tokenizer.pad_token_id] = -100

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    return outputs.loss


# ── Основное обучение ─────────────────────────────────────────────────────────

async def train(world):
    if not HAS_DEPS:
        print(f"❌ Зависимости не установлены: {MISSING}")
        print("   Запусти: pip install torch transformers peft accelerate sentencepiece")
        return

    # Определяем устройство
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU: {gpu_name} ({vram:.1f} GB VRAM)")
    else:
        device = "cpu"
        print(f"  CPU режим (медленнее, но работает)")

    print(f"\n🌲 SmolLM2 LoRA fine-tuning")
    print(f"   Rank: {world.rank} / {world.world_size - 1}")
    print(f"   Device: {device}")
    print(f"   Model: {MODEL_NAME}")
    print(f"   LoRA rank: {LORA_RANK}, layers: {LORA_LAYERS}")
    if world.is_available():
        print(f"   DiLoCo H: {DILOCO_H}")
    print()

    # Загружаем модель
    model, tokenizer = load_model_with_lora(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=INNER_LR,
        weight_decay=0.01,
    )

    # DiLoCo поверх LoRA весов
    if world.is_available():
        diloco = world.diloco(H=DILOCO_H, outer_lr=DILOCO_LR, quantize=True)
        diloco.init(get_lora_weights(model))

        # Синхронизируем начальные LoRA веса (все стартуют одинаково)
        print("  Синхронизируем начальные веса...")
        synced = await world.broadcast(get_lora_weights(model), src=0)
        set_lora_weights(model, synced)
        print("  ✅ Начальные веса синхронизированы\n")

    # Датасет для этого узла
    my_data = make_addition_dataset(rank=world.rank, world_size=world.world_size)
    print(f"  Данных у rank {world.rank}: {len(my_data)} примеров")
    print(f"  Шагов: {TOTAL_STEPS}, batch: {BATCH_SIZE}\n")

    # ── Training loop ─────────────────────────────────────────────────────────
    model.train()
    losses = []
    sync_count = 0
    t_start = time.time()

    for step in range(1, TOTAL_STEPS + 1):
        # Берём батч
        start_idx = ((step - 1) * BATCH_SIZE) % len(my_data)
        batch = my_data[start_idx: start_idx + BATCH_SIZE]
        if len(batch) < BATCH_SIZE:
            batch = batch + my_data[:BATCH_SIZE - len(batch)]

        # Forward + backward
        optimizer.zero_grad()
        loss = train_step(model, tokenizer, batch, device)
        loss.backward()

        # Gradient clipping (стабильность)
        torch.nn.utils.clip_grad_norm_(
            filter(lambda p: p.requires_grad, model.parameters()), 1.0
        )
        optimizer.step()

        loss_val = loss.item()
        losses.append(loss_val)

        # DiLoCo синхронизация
        if world.is_available():
            diloco.inner_step()

            if diloco.should_sync():
                sync_count += 1
                t_sync = time.time()

                new_weights = await diloco.sync(get_lora_weights(model))
                set_lora_weights(model, new_weights)

                dt_sync = (time.time() - t_sync) * 1000
                avg_loss = np.mean(losses[-DILOCO_H:])

                if world.rank == 0:
                    elapsed = time.time() - t_start
                    print(
                        f"  ⚡ Sync #{sync_count:3d} | step {step:4d}/{TOTAL_STEPS} | "
                        f"loss={avg_loss:.4f} | sync={dt_sync:.0f}мс | "
                        f"elapsed={elapsed:.0f}s"
                    )

        # Лог без синхронизации
        elif step % LOG_EVERY == 0:
            avg_loss = np.mean(losses[-LOG_EVERY:])
            elapsed = time.time() - t_start
            steps_per_sec = step / elapsed
            eta = (TOTAL_STEPS - step) / steps_per_sec
            print(
                f"  Step {step:4d}/{TOTAL_STEPS} | "
                f"loss={avg_loss:.4f} | "
                f"{steps_per_sec:.1f} steps/s | "
                f"ETA {eta:.0f}s"
            )

    # ── Результаты ────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    final_loss = np.mean(losses[-50:])

    print(f"\n{'='*55}")
    print(f"✅ Обучение завершено!")
    print(f"   Rank: {world.rank}")
    print(f"   Финальный loss: {final_loss:.4f}")
    print(f"   Время: {elapsed:.0f}с ({elapsed/60:.1f} мин)")
    if world.is_available():
        print(f"   Синхронизаций DiLoCo: {sync_count}")
    print(f"{'='*55}")

    # Сохраняем LoRA адаптер (только на координаторе)
    if world.rank == 0:
        save_dir = "./smollm2-lora-grove"
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        print(f"\n💾 LoRA адаптер сохранён в: {save_dir}")
        print(f"   Загрузка: from peft import PeftModel")
        print(f"   model = PeftModel.from_pretrained(base_model, '{save_dir}')")


async def main(world=None):
    if world is None:
        world = await grove_p2p.init_local()
    await train(world)


if __name__ == "__main__":
    asyncio.run(main())
