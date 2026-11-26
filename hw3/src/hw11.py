"""
Задача: Rowwise INT8 Quantization (Triton)
(дедлайн МСК: 06.12.2026 00:00 MSK)

Задача: построчная (per-row) симметричная квантизация

Дан 2D тензор X формы (N_ROWS, N_COLS) (fp16/fp32, CUDA, row-major, contiguous). Требуется вернуть квантизованный тензор Q:int8 той же формы и вектор absmaxs длины N_ROWS с максимумами по модулю для каждой строки.

Математика
Для каждой строки r:
- a_r = max_c |X[r, c]| — максимум по модулю в строке (без clamp);
- Q[r, c] = round(127.0 * X[r, c] / a_r) с записью в int8.

Требования
- Одно Triton-ядро, одна строка на программный блок. Ширину строки расширяем до ближайшей степени двойки P2 для удобной редукции (маскируем хвост).
- Использовать tl.load / tl.store и маскирование по столбцам.
- Обязательно использовать @triton.autotune с несколькими конфигурациями (см. сигнатуру ниже).
- Python-обёртка quantize_rowwise(x) возвращает (q_int8, absmaxs), где absmaxs.dtype == torch.float16 и absmaxs.shape == (N_ROWS,).
"""

import torch, math
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

@triton.autotune(
 configs=[
    triton.Config({"BLOCK_SIZE": 1024}, num_warps=2),
    triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
    triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
 ],
 key=["n_elements"],
)
@triton.jit
def _quantize_rowwise(x_ptr, output_ptr, output_maxs, n_elements,
                      BLOCK_SIZE: tl.constexpr, P2: tl.constexpr):
    # YOUR CODE HERE
    row = tl.program_id(0)
    cols = tl.arange(0, P2)
    offs = row * n_elements + cols
    mask = cols < n_elements
    _x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.max(tl.abs(_x))
    denominator = tl.where(absmax > 0, absmax, 1.0)
    Q = libdevice.nearbyint(127.0 * (_x / denominator)).to(tl.int8)
    tl.store(output_ptr + offs, Q, mask = mask)
    tl.store(output_maxs + row, absmax)


def quantize_rowwise(x: torch.Tensor):
    # YOUR CODE HERE
    assert x.dtype in {torch.float16, torch.float32}
    assert x.is_cuda
    assert len(x.shape) ==2
    N_ROWS, N_COLS = x.shape
    output = torch.zeros_like(x, device=x.device, dtype=torch.int8)
    output_maxs = torch.zeros(N_ROWS, device=x.device, dtype=torch.float16)
    _quantize_rowwise[(N_ROWS,)](x, output, output_maxs, N_COLS, P2=triton.next_power_of_2(N_COLS))
    return output, output_maxs