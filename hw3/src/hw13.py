"""12
Задача: INT8 MatMul with Fused Dequant (Triton)
(дедлайн МСК: 06.12.2026 00:00 MSK)

Задача: INT8 матмул с фьюзом деквантизации и биаса

Даны тензоры:
- X_q формы (B, IN) — int8 входные активации (row-major, contiguous);
- W_q формы (IN, OUT) — int8 веса (row-major, contiguous);
- s_x — fp32 скаляр масштаба для X_q (per-tensor);
- s_w — fp32 масштабы для W_q: либо скаляр (per-tensor), либо вектор формы (OUT,) для per-OUT-channel;
- bias — опционально fp16 вектор формы (OUT,).

Нужно вычислить выход Y формы (B, OUT) в fp16.
Математика (словами):
1) накапливайте произведения int8*int8 в int32: ACC[b, o] = sum_k X_q[b, k] * W_q[k, o];
2) вычислите масштаб на столбец o: alpha[o] = s_x * (s_w[o] при per-channel, иначе s_w);
3) примените масштаб после окончания цикла по k: Y[b, o] = fp16( fp32(ACC[b, o]) * alpha[o] + bias[o] (если задан) ).

Требования:
- Реализовать Triton-ядро, которое загружает тайлы int8 из X_q и W_q, аккумулирует в int32, применяет масштабы один раз после K-цикла (fused dequant), добавляет bias внутри ядра (если он есть) и пишет Y как fp16 (row-major).
- Поддержать per-channel и per-tensor варианты масштабов весов (constexpr-флаг PER_CHANNEL).
- Обязательно маскировать хвосты по всем измерениям.
- Использовать tl.load и tl.store.
- Обязательно использовать @triton.autotune с не менее чем 3 различными конфигурациями (BLOCK_M/N/K, num_warps, num_stages).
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
def _forward_int8_fused_kernel(x_q_ptr, x_scale_ptr,
                               w_q_ptr, w_scale_ptr,
                               b_ptr, y_ptr,
                               B, IN, OUT,
                               BLOCK_M: tl.constexpr,
                               BLOCK_N: tl.constexpr,
                               BLOCK_K: tl.constexpr,
                               PER_CHANNEL: tl.constexpr):
    # YOUR CODE HERE
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_q_ptr_s = x_q_ptr + offs_m[:, None] * IN + offs_k[None, :]
    w_q_ptr_s =  w_q_ptr + offs_k[:, None] * OUT + offs_n[None, :]

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)


    for k in range(0, tl.cdiv(IN, BLOCK_K)):
        _x = tl.load(x_q_ptr_s, mask=(offs_m[:, None] < B) & (offs_k[None, :] < IN - k * BLOCK_K), other=0.0)
        _w = tl.load(w_q_ptr_s, mask=(offs_k[:, None] < IN - k * BLOCK_K)  & (offs_n[None, :] < OUT), other=0.0)
        accumulator = tl.dot(_x, _w, accumulator)
        x_q_ptr_s += BLOCK_K
        w_q_ptr_s += BLOCK_K * OUT
    s_x = tl.load(x_scale_ptr)
    bias = tl.load(b_ptr + offs_n, mask=offs_n<OUT, other=0.0)
    if PER_CHANNEL == True:
        s_w = tl.load(w_scale_ptr + offs_n, mask=offs_n<OUT, other=0.0)
        alpha = s_x*s_w
        Y = (accumulator.to(tl.float32) * alpha + bias).to(tl.float16)
    else:
        s_w = tl.load(w_scale_ptr)
        alpha = s_x*s_w
        Y = (accumulator.to(tl.float32) * alpha + bias).to(tl.float16)
    tl.store(y_ptr +  offs_m[:, None] * OUT + offs_n[None, :], Y, mask=(offs_m[:, None] < B) & (offs_n[None, :] < OUT))



def matmul_int8_fused(x_q: torch.Tensor,
                      x_scale: torch.Tensor,
                      w_q: torch.Tensor,
                      w_scale: torch.Tensor,
                      bias: torch.Tensor | None = None,
                      *, per_channel: bool = True) -> torch.Tensor:
    """Вернуть Y = dequant(X_q) @ dequant(W_q) + bias, dtype fp16, shape (B, OUT)."""
    # YOUR CODE HERE
    assert all(e.is_cuda for e in (x_q, x_scale, w_q, w_scale))
    assert x_q.dtype == torch.int8 and w_q.dtype == torch.int8
    assert len(x_q.shape) ==2 and len(w_q.shape) ==2
    assert x_q.shape[1] == w_q.shape[0]
    B, IN = x_q.shape
    OUT = w_q.shape[1]
    assert x_scale.dtype == torch.float32
    assert x_scale.shape == (1,)
    assert w_scale.dtype == torch.float32
    if per_channel:
        assert w_scale.shape == (OUT,)
    else:
        assert w_scale.shape == (1,)
    if bias!=None:
        assert bias.is_cuda
        assert bias.shape == (OUT,)
    else:
        bias = torch.zeros((OUT, ), device=x_q.device, dtype=torch.float16)
    Y = torch.zeros((B, OUT), device=x_q.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]),triton.cdiv(OUT, meta["BLOCK_N"]))
    _forward_int8_fused_kernel[grid](x_q, x_scale, w_q, w_scale, bias, Y, B, IN, OUT, PER_CHANNEL=per_channel)
    return Y
