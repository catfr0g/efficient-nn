import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_stages=1),
    ],
    key=["n_elements"],
)
@triton.jit
def _quantize_global(x_ptr, absmax_inv_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # YOUR CODE HERE
    block = tl.program_id(0)
    offs = block*BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    _x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    absmax_cur = tl.load(absmax_inv_ptr)
    Q = libdevice.nearbyint(127.0 * (_x * absmax_cur)).to(tl.int8)
    tl.store(output_ptr + offs, Q, mask = mask)


def quantize_global(x: torch.Tensor):
    # YOUR CODE HERE
    assert x.dtype in {torch.float16, torch.float32}
    assert x.is_cuda
    n_elements = x.numel()
    assert n_elements>0
    absmax = x.abs().amax().reshape(1)
    absmax_fp32 = absmax.float()
    absmax_inv = torch.where(
        absmax_fp32 > 0,
        absmax_fp32.reciprocal(),
        torch.zeros_like(absmax_fp32),
    )
    output = torch.zeros_like(x, device=x.device, dtype=torch.int8)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _quantize_global[grid](x, absmax_inv, output, n_elements)
    return output, absmax
