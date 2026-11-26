
import torch
import triton
import triton.language as tl

@triton.jit
def _long_softmax_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    # YOUR CODE HERE
    row = tl.program_id(0)
    acc = 0.0
    row_max = -float("inf")
    for start in tl.range(0, T, B1):
        offs = start + tl.arange(0, B1)
        input_ptrs = x_ptr + row * T + offs
        val = tl.load(input_ptrs, mask=offs < T, other=-float("inf"))
        row_max = max(row_max, tl.max(val, axis=0))

    for start in tl.range(0, T, B1):
        offs = start + tl.arange(0, B1)
        input_ptrs = x_ptr + row * T + offs
        val = tl.load(input_ptrs, mask=offs < T, other=0.0)
        row_minus_max = val - row_max
        numerator = tl.exp2(row_minus_max * tl.log2(torch.e))
        tl.store(out_ptr + row * T + offs, numerator, mask=offs < T)

    acc = 0.0
    for start in tl.range(0, T, B1):
        offs = start + tl.arange(0, B1)
        out_ptr_row = out_ptr + row * T + offs
        val = tl.load(out_ptr_row, mask=offs < T, other=0.0)
        acc += tl.sum(val, axis=0)

    for start in tl.range(0, T, B1):
        offs = start + tl.arange(0, B1)
        out_ptr_row = out_ptr + row * T + offs
        val = tl.load(out_ptr_row, mask=offs < T, other=0.0)
        tl.store(out_ptr + row * T + offs, val/acc, mask=offs < T)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    # YOUR CODE HERE
    assert x.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    B1 = 128
    assert len(x.shape) == 2
    N0, T = x.shape
    grid = ((N0,))
    out_ptr =  torch.zeros((N0, T), device=x.device, dtype=x.dtype)
    _long_softmax_kernel[grid](x, out_ptr, N0, T, B1)
    return out_ptr