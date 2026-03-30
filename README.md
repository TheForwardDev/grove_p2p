# grove-p2p

<p align="center">
  <img src="docs/cover.png" alt="grove-p2p" width="100%">
</p>

> 🌲 Распределённое обучение ML-моделей через Yggdrasil + I2P + mDNS
> Вдохновлён [grove](https://github.com/swarnim-j/grove) — без привязки к локальной сети и Apple Silicon

**Язык / Language / 语言:**
[🇷🇺 Русский](#русский) · [🇬🇧 English](#english) · [🇨🇳 中文](#中文)

---

<a name="русский"></a>
# 🇷🇺 Русский

## Что это

grove-p2p позволяет объединить несколько машин — ноутбуки, VPS, десктопы — в кластер для совместного обучения нейросетей. Никакого облака, никаких учётных записей. Просто Python и сеть.

Ключевое отличие от оригинального grove: тот работает только в локальной WiFi-сети между MacBook через AWDL (протокол AirDrop). grove-p2p работает **везде** — через интернет, локалку, WiFi без роутера.

## Полный стек

<p align="center">
  <img src="docs/stack.png" alt="grove-p2p stack" width="100%">
</p>

```
┌──────────────────────────────────────────────────────────────┐
│                    ОБНАРУЖЕНИЕ ПИРОВ                          │
├──────────────┬───────────────┬──────────────┬───────────────┤
│  mDNS        │  I2P          │  Yggdrasil   │  Вручную      │
│  Локалка/    │  Анонимное,   │  По адресу   │  grove-p2p    │
│  WiFi, авто  │  интернет     │  (глобально) │  join IP port │
│  ~0.5с       │  ~30–60с      │  —           │  —            │
└──────┬───────┴──────┬────────┴──────┬───────┴──────┬────────┘
       └──────────────┴───────────────┴──────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │       TCP ТРАНСПОРТ       │
                  │  IPv4  (LAN / WiFi)       │
                  │  IPv6  (Yggdrasil)        │
                  │  WiFi Direct (без роутера)│
                  │  Протокол: length-prefix  │
                  │  + msgpack               │
                  └────────────┬─────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │   КОЛЛЕКТИВНЫЕ ОПЕРАЦИИ   │
                  │  all_reduce (среднее)     │
                  │  broadcast               │
                  │  barrier                 │
                  │  Топология: star         │
                  └────────────┬─────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │  АЛГОРИТМЫ СИНХРОНИЗАЦИИ  │
                  │                           │
                  │  DiLoCo                   │
                  │  H шагов → sync           │
                  │  Nesterov SGD outer opt.  │
                  │                           │
                  │  SparseLoCo               │
                  │  top-K% градиентов        │
                  │  ~32x меньше трафика      │
                  └───────────────────────────┘
```

## Когда что использовать

| Ситуация | Транспорт | Обнаружение | Команда |
|---|---|---|---|
| Два ноутбука, один WiFi | IPv4 LAN | mDNS авто | `grove-p2p start-local` |
| Два ноутбука, нет роутера | WiFi Direct | mDNS авто | `grove-p2p wifi-direct` |
| VPS + домашний ПК | Yggdrasil | I2P или вручную | `grove-p2p start` |
| Несколько VPS в датацентре | IPv4 LAN | mDNS авто | `grove-p2p start-local` |
| Нужна анонимность | Yggdrasil | I2P | `grove-p2p start --i2p` |

## Установка

```bash
pip install grove-p2p
```

**VPS / Linux (Debian, Ubuntu) — первая установка:**
```bash
sudo bash examples/setup_vps.sh
# Установит: PyTorch, transformers, peft, Yggdrasil, i2pd
```

**Опциональные зависимости:**
```bash
pip install torch transformers peft   # LLM fine-tuning
pip install qrcode                    # QR-коды для WiFi Direct
```

## Быстрый старт

### Локальная сеть (mDNS, авто)

```bash
# Машина A — координатор:
grove-p2p start-local train.py -n 1 --name my-cluster

# Машина B — воркер (находит сам):
grove-p2p join-local --name my-cluster
```

### Интернет (Yggdrasil)

```bash
# Машина A:
grove-p2p start train.py -n 1
# Выведет: grove-p2p join 200:cafe::1 9999

# Машина B:
grove-p2p join 200:cafe::1 9999 --script train.py
```

### Анонимно (I2P + Yggdrasil)

```bash
# Машина A:
grove-p2p start train.py -n 1 --i2p
# Выведет I2P destination (~516 символов base64)

# Машина B:
grove-p2p join --i2p --i2p-dest "aBcDe...=="
```

### Без роутера (WiFi Direct)

```bash
# Машина A — поднимает hotspot:
grove-p2p wifi-direct train.py -n 1 --name my-cluster
# Выведет SSID и пароль

# Машина B — подключается:
grove-p2p join-wifi GROVE-MY-CLUSTER пароль 10.42.0.1 9999
```

## Training script

```python
import asyncio
import grove_p2p

async def main(world=None):
    if world is None:
        world = await grove_p2p.init_local()

    model = MyModel()

    if world.is_available():
        # DiLoCo: синхронизация каждые H шагов
        diloco = world.diloco(
            H=500,
            outer_lr=0.7,
            quantize=True,   # 4-bit псевдо-градиенты
        )
        diloco.init(model.get_weights())

        # Все узлы стартуют с одинаковых весов
        synced = await world.broadcast(model.get_weights(), src=0)
        model.set_weights(synced)

    for step in range(total_steps):
        loss, grads = model.loss_and_grad(batch)
        model.apply_grads(grads)

        if world.is_available():
            diloco.inner_step()
            if diloco.should_sync():
                new_w = await diloco.sync(model.get_weights())
                model.set_weights(new_w)

if __name__ == "__main__":
    asyncio.run(main())
```

## Алгоритмы

### DiLoCo

Каждый узел тренируется H шагов независимо, потом синхронизирует «псевдо-градиенты» (разность весов до/после H шагов). Outer optimizer: Nesterov SGD.

```python
diloco = world.diloco(H=500, outer_lr=0.7, outer_momentum=0.9, quantize=False)
```

| RTT сети | Рекомендуемый H |
|---|---|
| < 10 мс (LAN) | 50–100 |
| 10–100 мс (Yggdrasil) | 100–500 |
| > 100 мс (I2P) | 500–2000 |

### SparseLoCo

То же что DiLoCo, но отправляет только top-K% значений. Остальное накапливается в error buffer и учитывается в следующем раунде. ~32x меньше трафика.

```python
sloco = world.sparseloco(H=30, topk=64, chunk=4096, outer_lr=1.0)
```

## Что реально обучать на VPS

| Модель | Параметры | RAM (LoRA) | VPS 2GB | VPS 4GB |
|---|---|---|---|---|
| SmolLM2-135M | 135M | ~300 MB | ✅ | ✅ |
| SmolLM2-360M | 360M | ~600 MB | ✅ | ✅ |
| SmolLM2-1.7B | 1.7B | ~2.5 GB | ❌ | ⚠️ int8 |
| GPT-2 small | 117M | ~250 MB | ✅ | ✅ |
| DistilBERT | 66M | ~150 MB | ✅ | ✅ |

4 VPS по 2 GB дают смысл когда данных много (>50K примеров) и задача не срочная — каждый узел видит свой шард, что улучшает генерализацию.

## Структура проекта

```
grove_p2p/
├── transport/
│   └── yggdrasil.py     TCP/IPv4+IPv6, framing, PeerConnection
├── discovery/
│   ├── mdns.py          UDP multicast 224.0.0.251, авто-обнаружение в LAN
│   ├── i2p.py           SAM bridge, анонимный rendezvous через I2P
│   └── wifi_direct.py   nmcli hotspot, P2P без роутера
├── collective/
│   └── ops.py           all_reduce, barrier, broadcast (star topology)
├── algorithms/
│   └── diloco.py        DiLoCo, SparseLoCo, E3M0 квантизация
├── world.py             World, init_coordinator / init_worker / init_local
├── cli.py               CLI: start / join / start-local / join-local / status
└── examples/
    ├── train_diloco.py          Базовый DiLoCo, pure numpy
    ├── train_sparseloco.py      SparseLoCo, меньше трафика
    ├── train_multinode.py       3+ узлов, локальная симуляция
    ├── train_pytorch.py         PyTorch интеграция
    ├── train_smollm2_lora.py    LoRA fine-tuning SmolLM2 (Linux/VPS)
    ├── train_vps_cpu.py         Оптимизировано для CPU без GPU
    ├── train_local_network.py   mDNS + WiFi Direct
    ├── benchmark.py             Сравнение single vs distributed
    ├── measure_latency.py       RTT + throughput + рекомендации H
    ├── setup_vps.sh             Установка на Debian/Ubuntu
    ├── Dockerfile               Docker образ
    └── docker-compose.yml       Multi-node через Docker
```

## Сравнение с оригинальным grove

| | grove (оригинал) | grove-p2p |
|---|---|---|
| **Платформа** | macOS + Apple Silicon | Linux, macOS, Windows |
| **ML фреймворк** | MLX | PyTorch + transformers |
| **Сеть** | AWDL (только LAN) | Yggdrasil / I2P / mDNS / WiFi Direct |
| **Обнаружение** | AWDL авто | mDNS (LAN) или I2P (интернет) |
| **Анонимность** | нет | опционально через I2P |
| **GPU** | Metal (M1/M2/M3) | CUDA или CPU |

## Требования

- Python 3.10+
- [Yggdrasil](https://yggdrasil-network.github.io/) — для работы через интернет
- [i2pd](https://i2pd.website/) — опционально, для анонимного обнаружения
- NetworkManager (`nmcli`) — для WiFi Direct
- PyTorch + transformers + peft — для LLM fine-tuning

## Лицензия

MIT

---

<a name="english"></a>
# 🇬🇧 English

## What is this

grove-p2p lets you combine multiple machines — laptops, VPS instances, desktops — into a cluster for collaborative neural network training. No cloud accounts, no infrastructure setup. Just Python and a network connection.

The key difference from the original [grove](https://github.com/swarnim-j/grove): grove works only on local WiFi between MacBooks via AWDL (the AirDrop protocol). grove-p2p works **anywhere** — over the internet, local networks, or direct WiFi without a router.

## Full Stack

```
┌──────────────────────────────────────────────────────────────┐
│                      PEER DISCOVERY                           │
├──────────────┬───────────────┬──────────────┬───────────────┤
│  mDNS        │  I2P          │  Yggdrasil   │  Manual       │
│  LAN / WiFi  │  Anonymous,   │  By address  │  grove-p2p    │
│  auto, ~0.5s │  internet     │  (global)    │  join IP port │
│              │  ~30–60s      │  —           │  —            │
└──────┬───────┴──────┬────────┴──────┬───────┴──────┬────────┘
       └──────────────┴───────────────┴──────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │       TCP TRANSPORT       │
                  │  IPv4  (LAN / WiFi)       │
                  │  IPv6  (Yggdrasil)        │
                  │  WiFi Direct (no router)  │
                  │  Protocol: length-prefix  │
                  │  + msgpack               │
                  └────────────┬─────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │   COLLECTIVE OPERATIONS   │
                  │  all_reduce (mean)        │
                  │  broadcast               │
                  │  barrier                 │
                  │  Topology: star          │
                  └────────────┬─────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │      SYNC ALGORITHMS      │
                  │                           │
                  │  DiLoCo                   │
                  │  H steps → sync           │
                  │  Nesterov SGD outer opt.  │
                  │                           │
                  │  SparseLoCo               │
                  │  top-K% gradients         │
                  │  ~32x less bandwidth      │
                  └───────────────────────────┘
```

## When to use what

| Scenario | Transport | Discovery | Command |
|---|---|---|---|
| Two laptops, same WiFi | IPv4 LAN | mDNS auto | `grove-p2p start-local` |
| Two laptops, no router | WiFi Direct | mDNS auto | `grove-p2p wifi-direct` |
| VPS + home PC, internet | Yggdrasil | I2P or manual | `grove-p2p start` |
| Multiple VPS, datacenter | IPv4 LAN | mDNS auto | `grove-p2p start-local` |
| Need anonymity | Yggdrasil | I2P | `grove-p2p start --i2p` |

## Installation

```bash
pip install grove-p2p
```

**VPS / Linux (Debian, Ubuntu):**
```bash
sudo bash examples/setup_vps.sh
# Installs: PyTorch, transformers, peft, Yggdrasil, i2pd
```

## Quick Start

### Local network (mDNS, automatic)

```bash
# Machine A — coordinator:
grove-p2p start-local train.py -n 1 --name my-cluster

# Machine B — worker (finds automatically):
grove-p2p join-local --name my-cluster
```

### Internet (Yggdrasil)

```bash
# Machine A:
grove-p2p start train.py -n 1
# Output: grove-p2p join 200:cafe::1 9999

# Machine B:
grove-p2p join 200:cafe::1 9999 --script train.py
```

### Anonymous (I2P + Yggdrasil)

```bash
# Machine A:
grove-p2p start train.py -n 1 --i2p
# Outputs I2P destination (~516 base64 chars)

# Machine B:
grove-p2p join --i2p --i2p-dest "aBcDe...=="
```

### Router-less (WiFi Direct)

```bash
# Machine A — creates hotspot:
grove-p2p wifi-direct train.py -n 1 --name my-cluster

# Machine B — connects:
grove-p2p join-wifi GROVE-MY-CLUSTER password 10.42.0.1 9999
```

## Training Script

```python
import asyncio
import grove_p2p

async def main(world=None):
    if world is None:
        world = await grove_p2p.init_local()

    model = MyModel()

    if world.is_available():
        diloco = world.diloco(H=500, outer_lr=0.7, quantize=True)
        diloco.init(model.get_weights())

        synced = await world.broadcast(model.get_weights(), src=0)
        model.set_weights(synced)

    for step in range(total_steps):
        loss, grads = model.loss_and_grad(batch)
        model.apply_grads(grads)

        if world.is_available():
            diloco.inner_step()
            if diloco.should_sync():
                new_w = await diloco.sync(model.get_weights())
                model.set_weights(new_w)

if __name__ == "__main__":
    asyncio.run(main())
```

## Algorithms

### DiLoCo

Each node trains independently for H steps, then syncs "pseudo-gradients" (weight delta across H steps). Outer optimizer: Nesterov SGD.

| Network RTT | Recommended H |
|---|---|
| < 10ms (LAN) | 50–100 |
| 10–100ms (Yggdrasil) | 100–500 |
| > 100ms (I2P) | 500–2000 |

### SparseLoCo

Same as DiLoCo but sends only top-K% values. The rest accumulates in an error buffer and is applied in the next round. ~32x less bandwidth.

## What you can train on a VPS

| Model | Params | RAM (LoRA) | 2GB VPS | 4GB VPS |
|---|---|---|---|---|
| SmolLM2-135M | 135M | ~300 MB | ✅ | ✅ |
| SmolLM2-360M | 360M | ~600 MB | ✅ | ✅ |
| SmolLM2-1.7B | 1.7B | ~2.5 GB | ❌ | ⚠️ int8 |
| GPT-2 small | 117M | ~250 MB | ✅ | ✅ |
| DistilBERT | 66M | ~150 MB | ✅ | ✅ |

## vs original grove

| | grove (original) | grove-p2p |
|---|---|---|
| **Platform** | macOS + Apple Silicon only | Linux, macOS, Windows |
| **ML framework** | MLX | PyTorch + transformers |
| **Network** | AWDL (local only) | Yggdrasil / I2P / mDNS / WiFi Direct |
| **Discovery** | AWDL automatic | mDNS (LAN) or I2P (internet) |
| **Anonymity** | None | Optional via I2P |
| **GPU** | Metal (M1/M2/M3) | CUDA or CPU |

## Requirements

- Python 3.10+
- [Yggdrasil](https://yggdrasil-network.github.io/) — for internet-based training
- [i2pd](https://i2pd.website/) — optional, for anonymous discovery
- NetworkManager (`nmcli`) — for WiFi Direct
- PyTorch + transformers + peft — for LLM fine-tuning

## License

MIT

---

<a name="中文"></a>
# 🇨🇳 中文

## 这是什么

grove-p2p 允许将多台机器——笔记本电脑、VPS 服务器、台式机——组合成集群，协同训练神经网络。无需云账户，无需复杂基础设施，只需 Python 和网络连接。

与原版 [grove](https://github.com/swarnim-j/grove) 的核心区别：原版仅能通过 AWDL（AirDrop 协议）在局域网 MacBook 间工作。grove-p2p **随处可用**——互联网、局域网，甚至无路由器的 WiFi 直连。

## 完整技术栈

```
┌──────────────────────────────────────────────────────────────┐
│                         节点发现层                            │
├──────────────┬───────────────┬──────────────┬───────────────┤
│  mDNS        │  I2P          │  Yggdrasil   │  手动         │
│  局域网/WiFi │  匿名互联网   │  全球IPv6    │  直接指定     │
│  自动, ~0.5秒│  ~30–60秒     │  地址连接    │  IP:端口      │
└──────┬───────┴──────┬────────┴──────┬───────┴──────┬────────┘
       └──────────────┴───────────────┴──────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │          传输层           │
                  │  IPv4 (局域网/WiFi)       │
                  │  IPv6 (Yggdrasil网络)     │
                  │  WiFi Direct (无路由器)   │
                  │  协议: 长度前缀 + msgpack │
                  └────────────┬─────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │        集体操作层         │
                  │  all_reduce (均值)        │
                  │  broadcast (广播)         │
                  │  barrier (屏障同步)       │
                  │  拓扑: 星型（经协调节点） │
                  └────────────┬─────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │        同步算法层         │
                  │                           │
                  │  DiLoCo                   │
                  │  每H步同步一次            │
                  │  Nesterov SGD 外部优化器  │
                  │                           │
                  │  SparseLoCo               │
                  │  仅传输 top-K% 梯度       │
                  │  节省约32倍带宽           │
                  └───────────────────────────┘
```

## 使用场景选择

| 场景 | 传输方式 | 节点发现 | 命令 |
|---|---|---|---|
| 两台笔记本，同一WiFi | IPv4 局域网 | mDNS自动 | `grove-p2p start-local` |
| 两台笔记本，无路由器 | WiFi Direct | mDNS自动 | `grove-p2p wifi-direct` |
| VPS + 家用PC，跨网络 | Yggdrasil | I2P或手动 | `grove-p2p start` |
| 数据中心多台VPS | IPv4 局域网 | mDNS自动 | `grove-p2p start-local` |
| 需要匿名性 | Yggdrasil | I2P | `grove-p2p start --i2p` |

## 安装

```bash
pip install grove-p2p
```

**VPS / Linux (Debian, Ubuntu):**
```bash
sudo bash examples/setup_vps.sh
# 自动安装: PyTorch, transformers, peft, Yggdrasil, i2pd
```

## 快速开始

### 局域网（mDNS，全自动）

```bash
# 机器 A — 协调节点:
grove-p2p start-local train.py -n 1 --name my-cluster

# 机器 B — 工作节点（自动发现）:
grove-p2p join-local --name my-cluster
```

### 互联网（Yggdrasil）

```bash
# 机器 A:
grove-p2p start train.py -n 1
# 输出: grove-p2p join 200:cafe::1 9999

# 机器 B:
grove-p2p join 200:cafe::1 9999 --script train.py
```

### 匿名连接（I2P + Yggdrasil）

```bash
# 机器 A:
grove-p2p start train.py -n 1 --i2p
# 输出 I2P 目标地址（~516个base64字符）

# 机器 B:
grove-p2p join --i2p --i2p-dest "aBcDe...=="
```

### 无路由器直连（WiFi Direct）

```bash
# 机器 A — 创建热点:
grove-p2p wifi-direct train.py -n 1 --name my-cluster
# 输出 SSID 和密码

# 机器 B — 连接热点:
grove-p2p join-wifi GROVE-MY-CLUSTER 密码 10.42.0.1 9999
```

## 训练脚本示例

```python
import asyncio
import grove_p2p

async def main(world=None):
    if world is None:
        world = await grove_p2p.init_local()

    model = MyModel()

    if world.is_available():
        # DiLoCo：每 H 步同步一次
        diloco = world.diloco(
            H=500,
            outer_lr=0.7,
            quantize=True,   # 4-bit伪梯度压缩，减少带宽
        )
        diloco.init(model.get_weights())

        # 所有节点从相同的初始权重开始
        synced = await world.broadcast(model.get_weights(), src=0)
        model.set_weights(synced)

    for step in range(total_steps):
        loss, grads = model.loss_and_grad(batch)
        model.apply_grads(grads)

        if world.is_available():
            diloco.inner_step()
            if diloco.should_sync():
                new_w = await diloco.sync(model.get_weights())
                model.set_weights(new_w)

if __name__ == "__main__":
    asyncio.run(main())
```

## 算法说明

### DiLoCo

每个节点独立训练 H 步，然后同步"伪梯度"（H步前后的权重差值）。外部优化器使用 Nesterov SGD。

| 网络延迟 | 推荐 H 值 |
|---|---|
| < 10ms（局域网） | 50–100 |
| 10–100ms（Yggdrasil） | 100–500 |
| > 100ms（I2P） | 500–2000 |

### SparseLoCo

与 DiLoCo 相同，但只传输 top-K% 的梯度值。未传输的值积累在误差缓冲区中下轮补偿。带宽减少约32倍。

## VPS 实际训练能力（4台 × 1–2vCPU / 2–4GB）

| 模型 | 参数量 | 内存(LoRA) | 2GB VPS | 4GB VPS |
|---|---|---|---|---|
| SmolLM2-135M | 1.35亿 | ~300MB | ✅ | ✅ |
| SmolLM2-360M | 3.6亿 | ~600MB | ✅ | ✅ |
| SmolLM2-1.7B | 17亿 | ~2.5GB | ❌ | ⚠️ int8 |
| GPT-2 small | 1.17亿 | ~250MB | ✅ | ✅ |
| DistilBERT | 0.66亿 | ~150MB | ✅ | ✅ |

4台弱VPS适合：数据量大（>5万样本）、任务不紧急、对隐私敏感（数据留在本地，只同步梯度）。

## 与原版 grove 的对比

| | grove（原版） | grove-p2p |
|---|---|---|
| **平台** | 仅 macOS + Apple Silicon | Linux、macOS、Windows |
| **ML框架** | MLX | PyTorch + transformers |
| **网络** | AWDL（仅局域网） | Yggdrasil / I2P / mDNS / WiFi Direct |
| **节点发现** | AWDL自动 | mDNS（局域网）/ I2P（互联网） |
| **匿名性** | 无 | 通过 I2P 可选 |
| **GPU** | Metal (M1/M2/M3) | CUDA 或 CPU |

## 系统要求

- Python 3.10+
- [Yggdrasil](https://yggdrasil-network.github.io/) — 互联网跨节点连接
- [i2pd](https://i2pd.website/) — 匿名节点发现（可选）
- NetworkManager (`nmcli`) — WiFi Direct 功能
- PyTorch + transformers + peft — LLM 微调

## 许可证

MIT
