"""
адача: INT8 Backward dX with Fused Dequant (Triton)
(дедлайн МСК: 06.12.2026 00:00 MSK)

Задача: беквард по входу с фьюзом деквантизации весов (INT8)

Дано:
- dY формы (B, OUT) — fp16 (row-major, contiguous) — апстрим-градиент;
- W_q формы (IN, OUT) — int8 (row-major, contiguous) — квантованные веса;
- s_w — fp32 масштабы для W_q: либо скаляр (per-tensor), либо вектор формы (OUT,) (per-OUT-channel).

Нужно вычислить dX формы (B, IN) в fp16:
- накапливайте dY @ (W_q_deq)^T в fp32, где W_q_deq = W_q * s_w (пер-столбец или скаляр);
- применяйте масштабы один раз после цикла по K (фьюз деквантизации на выходе тайла);
- запишите результат как fp16.

Математика (словами):
- W_q_deq[:, o] = W_q[:, o] * s_w[o] при per-channel, иначе * s_w_scalar;
- dX[b, i] = sum_k dY[b, k] * W_q_deq[i, k];
- хранение и доступ — row-major.

Требования:
- Реализовать Triton-ядро, которое грузит тайлы dY (fp16) и W_q (int8), аккумулирует в fp32, умножает на s_w (вектор по OUT или скаляр) внутри K-цикла или сразу после него один раз (разрешено умножать загружаемый тайл весов; важно, чтобы масштабы не применялись к каждому элементу повторно после суммирования);
- Маскировать хвосты по всем измерениям;
- Использовать tl.load и tl.store;
- Обязательно использовать @triton.autotune с не менее чем 3 конфигурациями (BLOCK_M/N/K, num_warps, num_stages);
- Поддержать режимы per_channel=True/False (constexpr-флаг PER_CHANNEL).
"""

import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 64},  num_warps=4, num_stages=2)
    ],
    key=["B", "IN", "OUT"],
)
@triton.jit
def _backward_dx_fused_kernel(dy_ptr, wq_ptr, w_scale_ptr, dx_ptr,
                              B, IN, OUT,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr,
                              PER_CHANNEL: tl.constexpr):
    # YOUR CODE HERE
    pid_b = tl.program_id(0)
    pid_in = tl.program_id(1)
    offs_b = pid_b * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_in = pid_in * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_out = tl.arange(0, BLOCK_K)
    dy_ptr_s = dy_ptr + offs_b[:, None] * OUT + offs_out[None, :]
    w_q_ptr_s =  wq_ptr + offs_in[None, :] * OUT + offs_out[:, None]
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if not PER_CHANNEL:
        s_w = tl.load(w_scale_ptr)
    for out in range(0, tl.cdiv(OUT, BLOCK_K)):
        _y = tl.load(dy_ptr_s, mask=(offs_b[:, None] < B) & (offs_out[None, :] < OUT - out * BLOCK_K), other=0.0)
        _w = tl.load(w_q_ptr_s, mask=(offs_out[:, None] < OUT - out * BLOCK_K)  & (offs_in[None, :] < IN), other=0.0)
        if PER_CHANNEL:
            global_out = offs_out + out * BLOCK_K
            s_w = tl.load(w_scale_ptr + global_out, mask=global_out<OUT, other=0.0)
            w_deq = (_w * s_w[:, None]).to(tl.float16)
        else:
            w_deq = (_w * s_w).to(tl.float16)
        accumulator = tl.dot(_y, w_deq, accumulator)
        dy_ptr_s += BLOCK_K
        w_q_ptr_s += BLOCK_K
    tl.store(
        dx_ptr +  offs_b[:, None] * IN + offs_in[None, :], accumulator.to(tl.float16),
        mask=(offs_b[:, None] < B) & (offs_in[None, :] < IN)
    )


def backward_dx_int8_fused(dy: torch.Tensor,
                           w_q: torch.Tensor,
                           w_scale: torch.Tensor,
                           *, per_channel: bool = True) -> torch.Tensor:
    """Вернуть dX = dY @ (dequant(W_q))^T, dtype fp16, shape (B, IN)."""
    # YOUR CODE HERE
    assert all(e.is_cuda for e in (dy, w_q, w_scale))
    assert all(i.dtype == e for i,e in zip((dy, w_q, w_scale),(torch.float16, torch.int8, torch.float32)))
    assert len(dy.shape) == 2 and len(w_q.shape) == 2
    assert dy.shape[1] == w_q.shape[1]
    B, OUT = dy.shape
    IN = w_q.shape[0]
    if per_channel:
        assert w_scale.shape == (OUT,)
    else:
        assert w_scale.shape == (1,)
    dX = torch.zeros((B, IN), device=dy.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]),triton.cdiv(IN, meta["BLOCK_N"]))
    _backward_dx_fused_kernel[grid](dy, w_q, w_scale, dX, B, IN, OUT, PER_CHANNEL= per_channel)
    return dX