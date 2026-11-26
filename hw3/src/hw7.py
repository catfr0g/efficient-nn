
import torch
import triton
import triton.language as tl

@triton.jit
def _long_sum_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    # YOUR CODE HERE
    row = tl.program_id(0)
    acc = 0.0
    for start in tl.range(0, T, B1):
        offs = start + tl.arange(0, B1)
        input_ptrs = x_ptr + row * T + offs
        val = tl.load(input_ptrs, mask=offs < T, other=0.0)
        acc += tl.sum(val, axis=0)
    tl.store(out_ptr + row, acc)



def sum_triton(x: torch.Tensor) -> torch.Tensor:
    # YOUR CODE HERE
    assert x.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    B1 = 128
    assert len(x.shape) == 2
    N0, T = x.shape
    grid = ((N0,))
    out_ptr =  torch.zeros((N0, ), device=x.device, dtype=x.dtype)
    _long_sum_kernel[grid](x, out_ptr, N0, T, B1)
    return out_ptr