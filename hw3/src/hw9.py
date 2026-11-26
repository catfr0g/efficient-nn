
import torch
import triton
import triton.language as tl


@triton.jit
def _flashatt_kernel(q_ptr, k_ptr, v_ptr, out_ptr, T, B1: tl.constexpr, LOG2E: tl.constexpr):
    # YOUR CODE HERE
    head = tl.program_id(0)
    m = -float('inf')
    l = 0.0
    acc = 0.0
    _q = tl.load(q_ptr + head).to(tl.float32)

    for j in tl.range(0, T, B1):
        offs = j + tl.arange(0, B1)
        mask = offs < T
        _k = tl.load(k_ptr + offs, mask=mask, other=0.0)
        _v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        s = _q * _k.to(tl.float32) * LOG2E
        s = tl.where(offs < T, s, -float("inf"))
        m_new = max(tl.max(s, axis=0), m)
        p = tl.exp2(s - m_new)
        alpha = tl.exp2(m - m_new)
        l = l * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p * _v, axis=0)
        m = m_new

    tl.store(out_ptr + head, acc/l)


def flashatt_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # YOUR CODE HERE
     B1: tl.constexpr = 128
     LOG2E: tl.constexpr = torch.log2(torch.tensor(torch.e)).item()
     assert q.is_cuda and k.is_cuda and v.is_cuda, 'Тензор должен быть на GPU (CUDA).'
     assert q.device == k.device == v.device, 'Тензор должен быть на одном GPU (CUDA).'
     assert len(q.shape) == len(k.shape) == len(v.shape) == 1
     assert q.shape[0] == k.shape[0] == v.shape[0]
     T = q.shape[0]
     z = torch.zeros((T,), device=q.device, dtype=q.dtype)
     _flashatt_kernel[(T,)](q, k, v, z, T, B1, LOG2E)
     return z