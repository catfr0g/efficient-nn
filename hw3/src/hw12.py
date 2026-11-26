"""13
Задача: Global INT8 Quantize + Transpose (Triton)
(дедлайн МСК: 06.12.2026 00:00 MSK)

Задача: глобальная симметричная квантизация в int8 с транспозированием

Дан 2D тензор X формы (M, N) (fp16/fp32, row-major, contiguous). Требуется:
1) вычислить absmax = max(|X|) (скаляр fp32);
2) квантизовать элементы по формуле Q = round(127 * X / denom), где denom = max(absmax, 127*1e-8);
3) записать результат в выходной тензор B формы (N, M) в int8 (то есть сразу хранить Q^T);
4) вернуть (B, absmax[1]) — обратите внимание: возвращаем именно absmax без клэмпа, a denom используется только во избежание деления на 0.

Требования:
- Реализовать одно Triton-ядро, которое загружает тайлы из A (X), квантизует и пишет в B (транспонируя индексы);
- Использовать tl.load / tl.store и маски по краям;
- Обязательно использовать @triton.autotune с не менее чем 3 конфигурациями (BLOCK_M/N, GROUP_M, num_warps/num_stages);
- Поддержать произвольные (но совместимые) страйды: у входа хотя бы одно измерение unit-stride, у выхода тоже хотя бы одно измерение unit-stride;
- Python-обёртка quantize_global_transpose(x) возвращает (q_T:int8[N,M], absmax:fp32[1]).
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "GROUP_M": 8}, num_warps=4, num_stages=2)
    ],
    key=["M", "N"],
)
@triton.jit
def _quantize_global_transpose(A, absmax_inv_ptr, B,
                              stride_am, stride_an,
                              stride_bn, stride_bm,
                              M, N,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr,
                              GROUP_M: tl.constexpr):
    # YOUR CODE HERE
    row = tl.program_id(0)
    col = tl.program_id(1)
    rows = row * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = col * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_a = rows[:, None] * stride_am +  cols[None, :] * stride_an
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    _a = tl.load(A + offs_a, mask=mask, other=0.0).to(tl.float32)
    absmax_cur = tl.load(absmax_inv_ptr)
    Q = libdevice.nearbyint(127.0 * (_a * absmax_cur)).to(tl.int8)
    offs_b = cols[None, :] * stride_bn + rows[:, None] * stride_bm
    tl.store(B + offs_b, Q, mask = mask)


def quantize_global_transpose(x: torch.Tensor):
    """Return (q_T:int8[N,M], absmax:fp32[1])."""
    # YOUR CODE HERE
    assert x.dtype in {torch.float16, torch.float32}
    assert x.is_cuda
    assert len(x.shape) ==2
    N_ROWS, N_COLS = x.shape
    output = torch.zeros((N_COLS, N_ROWS), device=x.device, dtype=torch.int8)
    absmax = x.abs().amax().reshape(1)
    absmax_fp32 = absmax.float()
    absmax_inv = absmax_fp32.clamp_min(127 * 1e-8).reciprocal()
    grid = lambda meta: (triton.cdiv(N_ROWS, meta["BLOCK_M"]),triton.cdiv(N_COLS, meta["BLOCK_N"]))
    _quantize_global_transpose[grid](x, absmax_inv,output, x.stride(0), x.stride(1), output.stride(0), output.stride(1), N_ROWS, N_COLS )
    return output, absmax_fp32