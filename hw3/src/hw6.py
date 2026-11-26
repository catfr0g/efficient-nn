import torch
import triton
import triton.language as tl

@triton.jit
def _mul_relu_block_back_kernel(x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    # YOUR CODE HERE
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    row_ids = pid1 * B1 + tl.arange(0, B1)
    col_ids = pid0 * B0 + tl.arange(0, B0)
    offs = row_ids[:, None] * N0 + col_ids[None, :]

    mask0 = col_ids < N0
    mask1 = row_ids < N1
    x = tl.load(x_ptr + col_ids, mask=mask0)
    y = tl.load(y_ptr + row_ids, mask=mask1)
    dz_tile = tl.load(dz_ptr + offs, mask=mask1[:, None] & mask0[None, :])

    u = y[:, None] * x[None, :]
    relu_mask = u > 0
    g = tl.where(relu_mask, y[:,None] * dz_tile, 0.0)
    dx = tl.sum(g, axis=0)

    tl.atomic_add(dx_ptr + col_ids, dx, mask=mask0)

def mul_relu_block_back_triton(x: torch.Tensor, y: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    # YOUR CODE HERE
    assert x.is_cuda and y.is_cuda and dz.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    B0 = 128
    B1 = 128
    N0 = x.numel()
    N1 = y.numel()
    grid = ((N0 + B0 - 1) // B0, (N1 + B1 - 1) // B1)
    dx =  torch.zeros((N0, ), device=x.device, dtype=x.dtype)
    _mul_relu_block_back_kernel[grid](x, y, dz, dx, N0, N1, B0, B1)
    return dx