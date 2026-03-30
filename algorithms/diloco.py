"""
algorithms/diloco.py

DiLoCo и SparseLoCo — алгоритмы федеративного обучения.

DiLoCo (Distributed Low-Communication):
  Каждый узел тренируется H шагов независимо (inner loop),
  потом синхронизирует "pseudo-gradients" с остальными.
  Pseudo-gradient = (старые веса - новые веса) / outer_lr

  Это работает потому что за H локальных шагов модель находит
  хорошее направление оптимизации, и это направление усредняется
  между всеми узлами.

SparseLoCo:
  То же, что DiLoCo, но отправляем только top-K% значений.
  Остальные накапливаются в error buffer и добавляются в следующем раунде.
  ~32x меньше трафика при почти той же точности.

Совместимость:
  Работает с любыми numpy-массивами (веса модели).
  Для PyTorch/MLX — конвертируй в numpy перед синхронизацией.
"""

import asyncio
import logging
import numpy as np
from typing import Dict, List, Optional, Any, TYPE_CHECKING
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from grove_p2p.collective.ops import CollectiveOps

logger = logging.getLogger("grove_p2p.algorithms")


# ─── Типы для весов модели ────────────────────────────────────────────────────

Weights = Dict[str, np.ndarray]


def weights_subtract(a: Weights, b: Weights) -> Weights:
    return {k: a[k] - b[k] for k in a}


def weights_add(a: Weights, b: Weights) -> Weights:
    return {k: a[k] + b[k] for k in a}


def weights_scale(w: Weights, scalar: float) -> Weights:
    return {k: v * scalar for k, v in w.items()}


def weights_copy(w: Weights) -> Weights:
    return {k: v.copy() for k, v in w.items()}


def weights_norm(w: Weights) -> float:
    """L2 норма всех весов."""
    return float(np.sqrt(sum(np.sum(v**2) for v in w.values())))


# ─── DiLoCo ───────────────────────────────────────────────────────────────────

@dataclass
class DiLoCoConfig:
    H: int = 500                # Число inner steps между синхронизациями
    outer_lr: float = 0.7       # Learning rate outer optimizer
    outer_momentum: float = 0.9 # Nesterov momentum для outer optimizer
    overlap: bool = False       # Асинхронная синхронизация (в фоне)
    quantize: bool = False      # E3M0 4-bit квантизация pseudo-gradients
    timeout: float = 300.0      # Таймаут синхронизации (сек)


class DiLoCo:
    """
    DiLoCo: Distributed Low-Communication Training.

    Использование:
        diloco = DiLoCo(config, collective)

        # Инициализируем с начальными весами
        diloco.init(model.get_weights())

        for step in range(total_steps):
            loss = train_step(model, batch)          # inner step
            diloco.inner_step()

            if diloco.should_sync():
                new_weights = await diloco.sync(model.get_weights())
                model.set_weights(new_weights)
    """

    def __init__(self, config: DiLoCoConfig, collective: "CollectiveOps"):
        self.config = config
        self.collective = collective
        self._step = 0
        self._reference_weights: Optional[Weights] = None
        self._outer_momentum_buffer: Optional[Weights] = None
        self._sync_task: Optional[asyncio.Task] = None
        self._pending_weights: Optional[Weights] = None

    def init(self, initial_weights: Weights) -> None:
        """Запомнить начальные веса как точку отсчёта."""
        self._reference_weights = weights_copy(initial_weights)
        self._outer_momentum_buffer = {
            k: np.zeros_like(v) for k, v in initial_weights.items()
        }
        logger.info(
            f"DiLoCo инициализирован: H={self.config.H}, "
            f"outer_lr={self.config.outer_lr}, "
            f"momentum={self.config.outer_momentum}"
        )

    def inner_step(self) -> None:
        """Вызывать после каждого inner training step."""
        self._step += 1

    def should_sync(self) -> bool:
        """True если пора синхронизироваться."""
        return self._step > 0 and self._step % self.config.H == 0

    async def sync(self, current_weights: Weights) -> Weights:
        """
        Синхронизировать pseudo-gradients с остальными узлами.

        1. Вычисляем pseudo-gradient = reference - current
           (это вектор "куда мы хотим двигаться")
        2. Квантизируем (опционально)
        3. All-reduce mean (усредняем направления всех узлов)
        4. Применяем outer optimizer (Nesterov SGD)
        5. Обновляем reference weights
        """
        sync_round = self._step // self.config.H
        logger.info(f"DiLoCo sync #{sync_round} (шаг {self._step})")

        assert self._reference_weights is not None, "Вызови init() перед sync()"

        # Pseudo-gradients: насколько сильно мы отклонились от начала раунда
        pseudo_grads = weights_subtract(self._reference_weights, current_weights)

        if self.config.quantize:
            pseudo_grads = _quantize_e3m0(pseudo_grads)

        # All-reduce: узнаём среднее направление по всем узлам
        avg_pseudo_grads = await self.collective.all_reduce_mean(
            pseudo_grads,
            timeout=self.config.timeout,
        )

        # Outer optimizer: Nesterov SGD
        # velocity = momentum * velocity + avg_pseudo_grads
        # new_reference = old_reference - outer_lr * (momentum * velocity + avg_pseudo_grads)
        cfg = self.config
        buf = self._outer_momentum_buffer

        new_buf = {}
        new_reference = {}
        for k in self._reference_weights:
            new_buf[k] = cfg.outer_momentum * buf[k] + avg_pseudo_grads[k]
            # Nesterov look-ahead:
            nesterov_grad = cfg.outer_momentum * new_buf[k] + avg_pseudo_grads[k]
            new_reference[k] = self._reference_weights[k] - cfg.outer_lr * nesterov_grad

        self._outer_momentum_buffer = new_buf
        self._reference_weights = new_reference

        pg_norm = weights_norm(avg_pseudo_grads)
        logger.info(
            f"DiLoCo sync #{sync_round} завершён. "
            f"|avg_pseudo_grads|={pg_norm:.4f}"
        )

        # Возвращаем новые reference weights как точку старта следующего раунда
        return weights_copy(new_reference)


# ─── SparseLoCo ───────────────────────────────────────────────────────────────

@dataclass
class SparseLoCoConfig:
    H: int = 30                  # Меньше H чем DiLoCo (топ-к компрессирует)
    outer_lr: float = 1.0
    topk: int = 64               # Сколько значений сохраняем per chunk
    chunk: int = 4096            # Размер чанка для top-k
    error_decay: float = 0.95    # Decay для error buffer
    overlap: bool = True
    timeout: float = 300.0


class SparseLoCo:
    """
    SparseLoCo: DiLoCo с top-K спарсификацией.

    Вместо передачи всех pseudo-gradients отправляем только top-K%
    самых больших по абсолютному значению элементов.
    Остальные накапливаются в error buffer и учитываются в следующем раунде.

    Это ~32x меньше трафика при H=30 против H=500 DiLoCo.
    """

    def __init__(self, config: SparseLoCoConfig, collective: "CollectiveOps"):
        self.config = config
        self.collective = collective
        self._step = 0
        self._reference_weights: Optional[Weights] = None
        self._error_buffer: Optional[Weights] = None

    def init(self, initial_weights: Weights) -> None:
        self._reference_weights = weights_copy(initial_weights)
        self._error_buffer = {
            k: np.zeros_like(v) for k, v in initial_weights.items()
        }
        logger.info(
            f"SparseLoCo инициализирован: H={self.config.H}, "
            f"topk={self.config.topk}/{self.config.chunk}"
        )

    def inner_step(self) -> None:
        self._step += 1

    def should_sync(self) -> bool:
        return self._step > 0 and self._step % self.config.H == 0

    async def sync(self, current_weights: Weights) -> Weights:
        sync_round = self._step // self.config.H
        logger.info(f"SparseLoCo sync #{sync_round}")

        pseudo_grads = weights_subtract(self._reference_weights, current_weights)

        # Добавляем накопленную ошибку с предыдущих раундов
        corrected_grads = {}
        for k in pseudo_grads:
            corrected_grads[k] = pseudo_grads[k] + self._error_buffer[k]

        # Top-K спарсификация
        sparse_grads, new_error = self._topk_sparsify(corrected_grads)

        # All-reduce (теперь данных ~32x меньше!)
        avg_sparse_grads = await self.collective.all_reduce_mean(
            sparse_grads,
            timeout=self.config.timeout,
        )

        # Обновляем error buffer
        self._error_buffer = {
            k: new_error[k] * self.config.error_decay
            for k in new_error
        }

        # Применяем обновление
        new_reference = {}
        for k in self._reference_weights:
            new_reference[k] = (
                self._reference_weights[k] - self.config.outer_lr * avg_sparse_grads[k]
            )

        self._reference_weights = new_reference

        # Считаем компрессию
        total_elements = sum(v.size for v in pseudo_grads.values())
        sent_elements = sum(np.count_nonzero(v) for v in sparse_grads.values())
        ratio = sent_elements / max(total_elements, 1)
        logger.info(
            f"SparseLoCo sync #{sync_round}: "
            f"отправили {sent_elements}/{total_elements} элементов "
            f"({ratio*100:.1f}%)"
        )

        return weights_copy(new_reference)

    def _topk_sparsify(
        self, grads: Weights
    ) -> tuple:
        """
        Для каждого chunk размером self.config.chunk:
        оставляем только top-K наибольших по |значению|,
        остальное идёт в error buffer.
        """
        sparse = {}
        error = {}
        cfg = self.config

        for key, grad in grads.items():
            flat = grad.flatten()
            sparse_flat = np.zeros_like(flat)
            error_flat = flat.copy()

            # Chunked top-k
            for start in range(0, len(flat), cfg.chunk):
                end = min(start + cfg.chunk, len(flat))
                chunk = flat[start:end]

                if len(chunk) <= cfg.topk:
                    # Chunk меньше topk — берём всё
                    sparse_flat[start:end] = chunk
                    error_flat[start:end] = 0.0
                else:
                    # Находим threshold для top-K
                    abs_chunk = np.abs(chunk)
                    threshold_idx = np.argpartition(abs_chunk, -cfg.topk)[-cfg.topk:]
                    mask = np.zeros(len(chunk), dtype=bool)
                    mask[threshold_idx] = True

                    sparse_flat[start:end][mask] = chunk[mask]
                    error_flat[start:end][mask] = 0.0  # Эти мы передали

            sparse[key] = sparse_flat.reshape(grad.shape)
            error[key] = error_flat.reshape(grad.shape)

        return sparse, error


# ─── Квантизация ──────────────────────────────────────────────────────────────

_E3M0_LEVELS = np.array([0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
# Пороги между уровнями (среднее соседних) для быстрого квантования через searchsorted
_E3M0_THRESHOLDS = np.array([0.125, 0.375, 0.75, 1.5, 3.0, 6.0])


def _quantize_e3m0(weights: Weights) -> Weights:
    """
    Симуляция E3M0 (4-bit: 3 бита экспонента, 0 бит мантисса).
    Использует searchsorted вместо broadcasting — O(N) память вместо O(N*7).
    """
    result = {}
    for key, arr in weights.items():
        signs = np.sign(arr)
        abs_arr = np.abs(arr)
        # searchsorted: для каждого значения находит индекс в отсортированных порогах
        indices = np.searchsorted(_E3M0_THRESHOLDS, abs_arr)
        quantized = signs * _E3M0_LEVELS[indices]
        result[key] = quantized.astype(arr.dtype)

    return result


# ─── Хелперы для PyTorch и MLX ───────────────────────────────────────────────

def pytorch_to_numpy(state_dict) -> Weights:
    """Конвертировать PyTorch state_dict в numpy weights."""
    return {k: v.detach().cpu().numpy() for k, v in state_dict.items()}


def numpy_to_pytorch(weights: Weights) -> Dict[str, Any]:
    """Конвертировать numpy weights в PyTorch-совместимый dict."""
    import torch
    return {k: torch.from_numpy(v) for k, v in weights.items()}


def mlx_to_numpy(params) -> Weights:
    """Конвертировать MLX параметры в numpy."""
    import mlx.core as mx
    result = {}
    def flatten(d, prefix=""):
        for k, v in d.items():
            full_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                flatten(v, full_key)
            else:
                result[full_key] = np.array(v)
    flatten(params)
    return result
