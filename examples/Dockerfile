# Dockerfile
# Базовый образ для grove-p2p на Linux VPS
#
# Сборка:
#   docker build -t grove-p2p -f examples/Dockerfile .
#
# Запуск координатора:
#   docker run -p 9999:9999 grove-p2p \
#     grove-p2p start /app/examples/train_vps_cpu.py -n 1
#
# Запуск воркера:
#   docker run grove-p2p \
#     grove-p2p join 172.17.0.2 9999 --script /app/examples/train_vps_cpu.py

FROM python:3.11-slim-bookworm

LABEL description="grove-p2p: distributed ML training over Yggdrasil + I2P"
LABEL maintainer="grove-p2p"

# Системные зависимости
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    wget \
    git \
    net-tools \
    iproute2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python зависимости (сначала requirements — кешируются лучше)
COPY pyproject.toml .
RUN pip install --no-cache-dir \
    numpy>=1.24 \
    msgpack>=1.0 \
    torch --index-url https://download.pytorch.org/whl/cpu \
    transformers>=4.40 \
    peft>=0.10 \
    datasets>=2.18 \
    accelerate>=0.28 \
    sentencepiece \
    tqdm

# Копируем grove-p2p
COPY . .
RUN pip install --no-cache-dir -e .

# Создаём папку для результатов
RUN mkdir -p /app/outputs

# Порт для Yggdrasil/TCP соединений
EXPOSE 9999

# Проверяем установку
RUN python -c "import grove_p2p; print('grove-p2p OK')"

CMD ["grove-p2p", "status"]
