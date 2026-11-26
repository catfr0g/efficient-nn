"""Tests for INT8 matrix multiplication with fused scales and optional bias.

Scalar scales use shape (1,). The reference forms exact integer products on
CPU, converts the accumulated result to FP32, applies scales and bias, then
casts to FP16. Test scales and biases use binary fractions.

Run from the repository root with:

    python -m unittest hw3.tests.test_13
"""

import unittest

import torch

from hw3.src.hw13 import _forward_int8_fused_kernel, matmul_int8_fused


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestMatmulInt8Fused(unittest.TestCase):
    def setUp(self) -> None:
        self.generator = torch.Generator(device="cuda").manual_seed(13)

    def make_inputs(
        self, shape: tuple[int, int, int], *, per_channel: bool, with_bias: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        b, inner, out = shape
        x = torch.randint(-8, 9, (b, inner), device="cuda", dtype=torch.int8,
                          generator=self.generator)
        w = torch.randint(-8, 9, (inner, out), device="cuda", dtype=torch.int8,
                          generator=self.generator)
        x_scale = torch.tensor([0.125], device="cuda", dtype=torch.float32)
        if per_channel:
            exponents = -(torch.arange(out, device="cuda", dtype=torch.float32) % 5 + 3)
            w_scale = torch.exp2(exponents)
        else:
            w_scale = torch.tensor([0.0625], device="cuda", dtype=torch.float32)
        bias = None
        if with_bias:
            bias = ((torch.arange(out, device="cuda") % 17 - 8) / 16).half()
        return x, x_scale, w, w_scale, bias

    def assert_matmul(
        self, x: torch.Tensor, x_scale: torch.Tensor,
        w: torch.Tensor, w_scale: torch.Tensor,
        bias: torch.Tensor | None = None, *, per_channel: bool,
    ) -> torch.Tensor:
        inputs = (x, x_scale, w, w_scale) + (() if bias is None else (bias,))
        original = tuple(tensor.clone() for tensor in inputs)

        # INT64 on CPU is an exact oracle; all test sums fit in INT32.
        accumulator = x.cpu().to(torch.int64) @ w.cpu().to(torch.int64)
        alpha = x_scale.cpu().reshape(()) * w_scale.cpu()
        expected = accumulator.float() * alpha.reshape(1, -1)
        if bias is not None:
            expected = expected + bias.cpu().float()[None, :]
        expected = expected.to(device=x.device, dtype=torch.float16)

        y = matmul_int8_fused(x, x_scale, w, w_scale, bias, per_channel=per_channel)

        self.assertIsInstance(y, torch.Tensor)
        self.assertEqual(y.shape, (x.shape[0], w.shape[1]))
        self.assertEqual(y.dtype, torch.float16)
        self.assertEqual(y.device, x.device)
        self.assertTrue(y.is_contiguous())
        self.assertTrue(torch.isfinite(y).all().item())
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        for tensor, before in zip(inputs, original):
            torch.testing.assert_close(tensor, before, rtol=0, atol=0)
        return y

    def test_shapes_and_scale_modes(self) -> None:
        shapes = (
            (1, 1, 1), (2, 3, 5), (7, 31, 9), (3, 5, 129),
            (64, 64, 64), (65, 64, 64), (64, 65, 64), (64, 64, 65),
            (65, 67, 129), (129, 131, 137), (5, 257, 3),
        )
        for per_channel in (False, True):
            for index, shape in enumerate(shapes):
                with self.subTest(shape=shape, per_channel=per_channel):
                    inputs = self.make_inputs(
                        shape, per_channel=per_channel, with_bias=bool(index % 2)
                    )
                    self.assert_matmul(*inputs, per_channel=per_channel)

    def test_known_per_channel_with_bias(self) -> None:
        x = torch.tensor([[1, 2, -3], [0, -1, 4]], device="cuda", dtype=torch.int8)
        w = torch.tensor([[2, -1], [3, 4], [-2, 5]], device="cuda", dtype=torch.int8)
        x_scale = torch.tensor([0.5], device="cuda", dtype=torch.float32)
        w_scale = torch.tensor([0.25, 0.125], device="cuda", dtype=torch.float32)
        bias = torch.tensor([0.5, -1.0], device="cuda", dtype=torch.float16)
        y = self.assert_matmul(x, x_scale, w, w_scale, bias, per_channel=True)
        expected = torch.tensor([[2.25, -1.5], [-0.875, 0.0]],
                                device="cuda", dtype=torch.float16)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)

    def test_known_per_tensor_without_bias(self) -> None:
        x = torch.tensor([[1, 2, -3], [0, -1, 4]], device="cuda", dtype=torch.int8)
        w = torch.tensor([[2, -1], [3, 4], [-2, 5]], device="cuda", dtype=torch.int8)
        x_scale = torch.tensor([0.5], device="cuda", dtype=torch.float32)
        w_scale = torch.tensor([0.25], device="cuda", dtype=torch.float32)
        y = self.assert_matmul(x, x_scale, w, w_scale, per_channel=False)
        expected = torch.tensor([[1.75, -1.0], [-1.375, 2.0]],
                                device="cuda", dtype=torch.float16)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)

    def test_different_channel_scales(self) -> None:
        x = torch.ones((3, 129), device="cuda", dtype=torch.int8)
        x[1] = 2
        x[2] = -1
        w = torch.ones((129, 137), device="cuda", dtype=torch.int8)
        x_scale = torch.tensor([0.125], device="cuda", dtype=torch.float32)
        exponents = -(torch.arange(137, device="cuda", dtype=torch.float32) % 5 + 3)
        w_scale = torch.exp2(exponents)
        self.assert_matmul(x, x_scale, w, w_scale, per_channel=True)

    def test_bias_only_is_added_once(self) -> None:
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                x, sx, w, sw, bias = self.make_inputs(
                    (65, 129, 131), per_channel=per_channel, with_bias=True
                )
                x.zero_()
                y = self.assert_matmul(x, sx, w, sw, bias, per_channel=per_channel)
                torch.testing.assert_close(y, bias[None, :].expand_as(y), rtol=0, atol=0)

    def test_zero_weights_without_bias(self) -> None:
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                x, sx, w, sw, _ = self.make_inputs(
                    (3, 131, 67), per_channel=per_channel, with_bias=False
                )
                w.zero_()
                y = self.assert_matmul(x, sx, w, sw, per_channel=per_channel)
                torch.testing.assert_close(y, torch.zeros_like(y), rtol=0, atol=0)

    def test_values_only_in_k_tail(self) -> None:
        x = torch.zeros((3, 131), device="cuda", dtype=torch.int8)
        w = torch.zeros((131, 5), device="cuda", dtype=torch.int8)
        x[:, -1] = torch.tensor([1, 2, -3], device="cuda", dtype=torch.int8)
        w[-1] = torch.tensor([1, -2, 3, -4, 5], device="cuda", dtype=torch.int8)
        sx = torch.tensor([0.5], device="cuda", dtype=torch.float32)
        sw = torch.full((5,), 0.25, device="cuda", dtype=torch.float32)
        self.assert_matmul(x, sx, w, sw, per_channel=True)

    def test_large_integer_accumulators(self) -> None:
        x = torch.full((2, 4097), 127, device="cuda", dtype=torch.int8)
        x[1] = -128
        w = torch.empty((4097, 3), device="cuda", dtype=torch.int8)
        w[:, 0] = 127
        w[:, 1] = -128
        w[:, 2] = ((torch.arange(4097, device="cuda") % 2) * 2 - 1) * 127
        sx = torch.tensor([2.0 ** -10], device="cuda", dtype=torch.float32)
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                scales = [2.0 ** -10, 2.0 ** -11, 2.0 ** -12] if per_channel else [2.0 ** -10]
                sw = torch.tensor(scales, device="cuda", dtype=torch.float32)
                self.assert_matmul(x, sx, w, sw, per_channel=per_channel)

    def test_cancellation_between_k_tiles(self) -> None:
        x = torch.ones((2, 129), device="cuda", dtype=torch.int8)
        x[1] = -1
        w = torch.empty((129, 3), device="cuda", dtype=torch.int8)
        w[:64] = 127
        w[64:128] = -127
        w[-1] = torch.tensor([1, 2, -3], device="cuda", dtype=torch.int8)
        sx = torch.tensor([0.125], device="cuda", dtype=torch.float32)
        sw = torch.tensor([0.25, 0.5, 0.125], device="cuda", dtype=torch.float32)
        bias = torch.tensor([0.5, -0.25, 0.0], device="cuda", dtype=torch.float16)
        self.assert_matmul(x, sx, w, sw, bias, per_channel=True)

    def test_scalar_and_constant_channel_scales_agree(self) -> None:
        x, sx, w, _, bias = self.make_inputs((5, 131, 9), per_channel=True, with_bias=True)
        scalar = torch.tensor([0.0625], device="cuda", dtype=torch.float32)
        channels = scalar.repeat(9)
        per_tensor = self.assert_matmul(x, sx, w, scalar, bias, per_channel=False)
        per_channel = self.assert_matmul(x, sx, w, channels, bias, per_channel=True)
        torch.testing.assert_close(per_tensor, per_channel, rtol=0, atol=0)

    def test_zero_scales(self) -> None:
        for per_channel in (False, True):
            for zero_input_scale in (False, True):
                with self.subTest(per_channel=per_channel, zero_input_scale=zero_input_scale):
                    x, sx, w, sw, bias = self.make_inputs(
                        (3, 129, 7), per_channel=per_channel, with_bias=True
                    )
                    if zero_input_scale:
                        sx.zero_()
                    else:
                        sw.zero_()
                    self.assert_matmul(x, sx, w, sw, bias, per_channel=per_channel)

    def test_repeated_calls_switching_scale_modes(self) -> None:
        for per_channel in (False, True, False):
            with self.subTest(per_channel=per_channel):
                inputs = self.make_inputs((5, 131, 9), per_channel=per_channel, with_bias=True)
                self.assert_matmul(*inputs, per_channel=per_channel)


class TestMatmulInt8FusedValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        x = torch.ones((2, 3), dtype=torch.int8)
        w = torch.ones((3, 5), dtype=torch.int8)
        sx = torch.tensor([0.125], dtype=torch.float32)
        sw = torch.full((5,), 0.25, dtype=torch.float32)
        with self.assertRaises(AssertionError):
            matmul_int8_fused(x, sx, w, sw)

    def test_at_least_three_distinct_configs(self) -> None:
        signatures = {
            (tuple(sorted(config.kwargs.items())), config.num_warps, config.num_stages)
            for config in _forward_int8_fused_kernel.configs
        }
        self.assertGreaterEqual(len(signatures), 3)


if __name__ == "__main__":
    unittest.main()
