# examples/

Примеры использования grove-p2p.

---

## Список примеров

| Файл | Что демонстрирует | Где запускать |
|---|---|---|
| `train_diloco.py` | Базовый DiLoCo, pure numpy | везде |
| `train_sparseloco.py` | SparseLoCo — ~32x меньше трафика | везде |
| `train_multinode.py` | 3+ узла, локальная симуляция | везде |
| `train_pytorch.py` | Интеграция с PyTorch | GPU/CPU |
| `train_smollm2_lora.py` | LoRA fine-tuning SmolLM2-135M (как в оригинальном grove) | VPS/GPU/CPU |
| `train_vps_cpu.py` | Оптимизировано под слабые VPS без GPU | любой Linux VPS |
| `benchmark.py` | Сравнение single vs distributed | везде |
| `measure_latency.py` | Измерение RTT и throughput Yggdrasil | между машинами |
| `setup_vps.sh` | Установка всего на Debian/Ubuntu | VPS |
| `Dockerfile` | Docker образ | Docker |
| `docker-compose.yml` | Кластер в Docker (тест без Yggdrasil) | Docker |

---

## Быстрый старт на VPS (Ubuntu/Debian)

```bash
# 1. Установить всё (Yggdrasil + i2pd + Python + PyTorch)
sudo bash examples/setup_vps.sh

# 2. Проверить
grove-p2p status

# 3. Запустить обучение
grove-p2p start examples/train_smollm2_lora.py -n 1
```

На другом VPS:
```bash
grove-p2p join <ygg_addr> 9999 --script examples/train_smollm2_lora.py
```

---

## Один компьютер (тест без сети)

```bash
python examples/train_diloco.py
python examples/train_multinode.py --local-sim 3
python examples/benchmark.py
python examples/measure_latency.py local
python examples/train_vps_cpu.py
```

---

## Docker (тест на одном VPS)

```bash
# Поднять координатор + 1 воркер
docker-compose up --build

# Масштабировать до 3 воркеров
docker-compose up --build --scale worker=3
```

---

## Как выбрать пример

```
Первый раз?
└── train_diloco.py

VPS без GPU?
└── train_vps_cpu.py  (чистый numpy, работает везде)

VPS с GPU или MacBook?
└── train_smollm2_lora.py  (настоящий LLM, аналог оригинального grove)

Медленный канал?
└── train_sparseloco.py

Много узлов (3+)?
└── train_multinode.py

Понять производительность сети?
├── benchmark.py
└── measure_latency.py  (запускать на двух машинах)

Новый VPS с нуля?
└── setup_vps.sh
```

---

## SmolLM2 LoRA — детали

`train_smollm2_lora.py` делает то же что разработчик grove на MacBook (MLX),
но для Linux через PyTorch + HuggingFace PEFT:

- Модель: `HuggingFaceTB/SmolLM2-135M-Instruct` (~270 MB)
- LoRA: rank=8, только последние 4 слоя → ~10K обучаемых параметров
- Задача: таблица сложения (1+1 до 99+99)
- Синхронизируем только LoRA веса через DiLoCo — очень мало трафика

Требования:
```bash
pip install torch transformers peft accelerate sentencepiece
```

На CPU одна эпоха займёт ~20-40 мин. На GPU (даже старом) — 2-5 мин.
