import torch
import triton
import triton.language as tl

@triton.jit
def _outer_add_kernel(x_ptr, y_ptr, z_ptr, N0: tl.constexpr, N1: tl.constexpr):
    # YOUR CODE HERE
    pid = tl.program_id(axis=0)
    row_ids = tl.arange(0,N1)
    col_ids = tl.arange(0,N0)
    x = tl.load(x_ptr + col_ids)
    y = tl.load(y_ptr + row_ids)
    z = y[:, None] + x[None, :]
    offs = row_ids[:, None] * N0 + col_ids[None, :]
    tl.store(z_ptr + offs, z)


def outer_vector_add_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # YOUR CODE HERE
    assert x.is_cuda and y.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    N0 = x.numel()
    N1 = y.numel()
    grid = (1,)
    z =  torch.empty((N1, N0), device=x.device, dtype=x.dtype)
    _outer_add_kernel[grid](x, y, z, N0, N1)
    return z

