#!/bin/bash
# setup_vps.sh — Установка grove-p2p на Debian/Ubuntu VPS
# Использование:
#   sudo bash setup_vps.sh          # полная установка
#   sudo bash setup_vps.sh --no-i2p # без i2pd
#   sudo bash setup_vps.sh --no-gpu # принудительно CPU

set -e
NO_I2P=false; NO_GPU=false
for arg in "$@"; do case $arg in --no-i2p) NO_I2P=true;; --no-gpu) NO_GPU=true;; esac; done

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[grove-p2p]${NC} $1"; }
success() { echo -e "${GREEN}[✓]${NC} $1"; }
warn()    { echo -e "${YELLOW}[!]${NC} $1"; }

echo "╔══════════════════════════════════╗"
echo "║  grove-p2p VPS Setup (Debian/Ubuntu) ║"
echo "╚══════════════════════════════════╝"

# GPU check
HAS_GPU=false
if [ "$NO_GPU" = false ] && command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    HAS_GPU=true; success "GPU: $GPU_NAME"
else
    warn "GPU не найден — используем CPU"
fi

# 1. Системные пакеты
info "Системные пакеты..."
apt-get update -qq
apt-get install -y -qq python3 python3-pip python3-venv python3-dev \
    build-essential curl wget git net-tools iproute2 lsb-release gnupg2 tmux

# 2. Python venv
VENV="$HOME/grove-venv"
[ ! -d "$VENV" ] && python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip -q
success "venv: $VENV"

# 3. PyTorch
info "PyTorch..."
if [ "$HAS_GPU" = true ]; then
    CUDA_VER=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d. -f1)
    [ "$CUDA_VER" -ge 12 ] && \
        pip install torch --index-url https://download.pytorch.org/whl/cu121 -q || \
        pip install torch --index-url https://download.pytorch.org/whl/cu118 -q
    success "PyTorch + CUDA $CUDA_VER"
else
    pip install torch --index-url https://download.pytorch.org/whl/cpu -q
    success "PyTorch CPU"
fi

# 4. ML зависимости
info "ML зависимости..."
pip install -q transformers>=4.40 peft>=0.10 datasets accelerate \
    bitsandbytes sentencepiece msgpack numpy tqdm
success "transformers, peft, datasets установлены"

# 5. grove-p2p
GROVE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pip install -e "$GROVE_ROOT" -q 2>/dev/null && success "grove-p2p установлен" || \
    { echo "export PYTHONPATH=$GROVE_ROOT:\$PYTHONPATH" >> ~/.bashrc; warn "PYTHONPATH добавлен в .bashrc"; }

# 6. Yggdrasil
info "Yggdrasil..."
ARCH=$(dpkg --print-architecture); YGG_VER="0.5.8"
YGG_URL="https://github.com/yggdrasil-network/yggdrasil-go/releases/download/v${YGG_VER}/yggdrasil-${YGG_VER}-${ARCH}.deb"
if wget -q "$YGG_URL" -O /tmp/yggdrasil.deb 2>/dev/null; then
    dpkg -i /tmp/yggdrasil.deb >/dev/null 2>&1 || { apt-get install -f -y -q; dpkg -i /tmp/yggdrasil.deb >/dev/null; }
    rm /tmp/yggdrasil.deb
    [ ! -f /etc/yggdrasil/yggdrasil.conf ] && { mkdir -p /etc/yggdrasil; yggdrasil -genconf > /etc/yggdrasil/yggdrasil.conf; }
    systemctl enable yggdrasil >/dev/null 2>&1; systemctl restart yggdrasil >/dev/null 2>&1; sleep 2
    YGG_ADDR=$(ip -6 addr show tun0 2>/dev/null | grep "inet6 2" | awk '{print $2}' | cut -d/ -f1 | head -1)
    success "Yggdrasil $YGG_VER | адрес: ${YGG_ADDR:-'(ещё получается)'}"
else
    warn "Не удалось скачать Yggdrasil. Установи вручную с github.com/yggdrasil-network"
fi

# 7. i2pd (опционально)
if [ "$NO_I2P" = false ]; then
    info "i2pd..."
    apt-get install -y -qq i2pd 2>/dev/null && {
        grep -q "^\[sam\]" /etc/i2pd/i2pd.conf 2>/dev/null || \
            printf "\n[sam]\nenabled = true\naddress = 127.0.0.1\nport = 7656\n" >> /etc/i2pd/i2pd.conf
        systemctl enable i2pd >/dev/null 2>&1; systemctl restart i2pd >/dev/null 2>&1
        success "i2pd + SAM bridge (127.0.0.1:7656)"
    } || warn "i2pd не установлен — попробуй: apt install i2pd"
fi

# Итог
echo ""
echo "══════════════════════════════════════"
python3 -c "import torch; print(f'  PyTorch {torch.__version__} ✓')" 2>/dev/null
python3 -c "import transformers; print(f'  transformers {transformers.__version__} ✓')" 2>/dev/null
python3 -c "import peft; print(f'  peft {peft.__version__} ✓')" 2>/dev/null
systemctl is-active --quiet yggdrasil 2>/dev/null && echo "  Yggdrasil ✓" || echo "  Yggdrasil ✗"
[ "$NO_I2P" = false ] && { systemctl is-active --quiet i2pd 2>/dev/null && echo "  i2pd ✓" || echo "  i2pd ✗"; }
echo ""
echo "  source $VENV/bin/activate"
echo "  grove-p2p status"
echo "══════════════════════════════════════"
success "Готово!"
