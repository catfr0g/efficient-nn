import torch
import triton
import triton.language as tl

@triton.jit
def _outer_add_block_kernel(x_ptr, y_ptr, z_ptr, N0: tl.constexpr, N1: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr):
    # YOUR CODE HERE
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    row_ids = pid1 * B1 + tl.arange(0, B1)
    col_ids = pid0 * B0 + tl.arange(0, B0)
    mask0 = col_ids < N0
    mask1 = row_ids < N1
    x = tl.load(x_ptr + col_ids, mask=mask0)
    y = tl.load(y_ptr + row_ids, mask=mask1)
    z = y[:, None] + x[None, :]
    offs = row_ids[:, None] * N0 + col_ids[None, :]
    tl.store(z_ptr + offs, z, mask=mask1[:, None] & mask0[None, :])


def add_vec_block_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # YOUR CODE HERE
    assert x.is_cuda and y.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    B0 = 128
    B1 = 128
    N0 = x.numel()
    N1 = y.numel()
    grid = ((N0 + B0 - 1) // B0, (N1 + B1 - 1) // B1)
    z =  torch.empty((N1, N0), device=x.device, dtype=x.dtype)
    _outer_add_block_kernel[grid](x, y, z, N0, N1, B0, B1)
    return z

