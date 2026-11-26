"""Tests for dX = dY @ dequant(W_q).T, with FP32 accumulation and FP16 output.

Scalar scales use shape (1,). Binary inputs/scales cover exact examples;
non-binary scales use tolerance for FP16 operands and output rounding.

Run from the repository root with:

    python -m unittest hw3.tests.test_14
"""

import unittest

import torch

from hw3.src.hw14 import _backward_dx_fused_kernel, backward_dx_int8_fused


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestBackwardDxInt8Fused(unittest.TestCase):
    def setUp(self) -> None:
        self.generator = torch.Generator(device="cuda").manual_seed(14)

    def make_inputs(
        self, shape: tuple[int, int, int], *, per_channel: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, inner, out = shape
        dy = torch.randint(-8, 9, (b, out), device="cuda", generator=self.generator)
        dy = (dy / 8).half()
        w = torch.randint(-16, 17, (inner, out), device="cuda", dtype=torch.int8,
                          generator=self.generator)
        if per_channel:
            exponents = -(torch.arange(out, device="cuda", dtype=torch.float32) % 5 + 2)
            scale = torch.exp2(exponents)
        else:
            scale = torch.tensor([0.125], device="cuda", dtype=torch.float32)
        return dy, w, scale

    def assert_dx(
        self, dy: torch.Tensor, w: torch.Tensor, scale: torch.Tensor,
        *, per_channel: bool,
    ) -> torch.Tensor:
        inputs = (dy, w, scale)
        original = tuple(tensor.clone() for tensor in inputs)
        # CPU FP32 avoids CUDA's optional TF32 reference-matmul behavior.
        dequantized_weights = w.cpu().float() * scale.cpu().reshape(1, -1)
        expected = dy.cpu().float() @ dequantized_weights.t()
        expected = expected.to(device=dy.device, dtype=torch.float16)

        dx = backward_dx_int8_fused(dy, w, scale, per_channel=per_channel)

        self.assertIsInstance(dx, torch.Tensor)
        self.assertEqual(dx.shape, (dy.shape[0], w.shape[0]))
        self.assertEqual(dx.dtype, torch.float16)
        self.assertEqual(dx.device, dy.device)
        self.assertTrue(dx.is_contiguous())
        self.assertTrue(torch.isfinite(dx).all().item())
        torch.testing.assert_close(dx, expected, rtol=1e-3, atol=1e-3)
        for tensor, before in zip(inputs, original):
            torch.testing.assert_close(tensor, before, rtol=0, atol=0)
        return dx

    def test_shapes_and_scale_modes(self) -> None:
        shapes = (
            (1, 1, 1), (2, 3, 5), (7, 9, 31), (3, 129, 5),
            (64, 64, 64), (65, 64, 64), (64, 65, 64), (64, 64, 65),
            (65, 129, 67), (129, 137, 131), (3, 5, 257),
        )
        for per_channel in (False, True):
            for shape in shapes:
                with self.subTest(shape=shape, per_channel=per_channel):
                    inputs = self.make_inputs(shape, per_channel=per_channel)
                    self.assert_dx(*inputs, per_channel=per_channel)

    def test_known_per_channel(self) -> None:
        dy = torch.tensor([[2.0, -1.0], [0.5, 3.0]],
                          device="cuda", dtype=torch.float16)
        w = torch.tensor([[1, 2], [3, -4], [-2, 5]], device="cuda", dtype=torch.int8)
        scale = torch.tensor([0.5, 0.25], device="cuda", dtype=torch.float32)
        dx = self.assert_dx(dy, w, scale, per_channel=True)
        expected = torch.tensor([[0.5, 4.0, -3.25], [1.75, -2.25, 3.25]],
                                device="cuda", dtype=torch.float16)
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)

    def test_known_per_tensor(self) -> None:
        dy = torch.tensor([[2.0, -1.0], [0.5, 3.0]],
                          device="cuda", dtype=torch.float16)
        w = torch.tensor([[1, 2], [3, -4], [-2, 5]], device="cuda", dtype=torch.int8)
        scale = torch.tensor([0.25], device="cuda", dtype=torch.float32)
        dx = self.assert_dx(dy, w, scale, per_channel=False)
        expected = torch.tensor([[0.0, 2.5, -2.25], [1.625, -2.625, 3.5]],
                                device="cuda", dtype=torch.float16)
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)

    def test_channel_scale_cannot_be_factored_out_of_sum(self) -> None:
        dy = torch.ones((1, 2), device="cuda", dtype=torch.float16)
        w = torch.tensor([[2, -2]], device="cuda", dtype=torch.int8)
        scale = torch.tensor([0.5, 0.25], device="cuda", dtype=torch.float32)
        dx = self.assert_dx(dy, w, scale, per_channel=True)
        # Unscaled products sum to zero, but 2 * 0.5 - 2 * 0.25 == 0.5.
        torch.testing.assert_close(dx, torch.full_like(dx, 0.5), rtol=0, atol=0)

    def test_scales_follow_out_reduction_indices(self) -> None:
        dy = torch.ones((3, 131), device="cuda", dtype=torch.float16)
        dy[1] = 2.0
        dy[2] = -0.5
        w = torch.ones((5, 131), device="cuda", dtype=torch.int8)
        scale = (torch.arange(131, device="cuda", dtype=torch.float32) % 7 + 1) / 128
        self.assert_dx(dy, w, scale, per_channel=True)

    def test_scalar_scale_is_applied_once(self) -> None:
        dy = torch.ones((3, 129), device="cuda", dtype=torch.float16)
        w = torch.ones((5, 129), device="cuda", dtype=torch.int8)
        scale = torch.tensor([0.25], device="cuda", dtype=torch.float32)
        dx = self.assert_dx(dy, w, scale, per_channel=False)
        torch.testing.assert_close(dx, torch.full_like(dx, 32.25), rtol=0, atol=0)

    def test_zero_operands(self) -> None:
        for per_channel in (False, True):
            for zero_dy in (False, True):
                with self.subTest(per_channel=per_channel, zero_dy=zero_dy):
                    dy, w, scale = self.make_inputs((3, 67, 129), per_channel=per_channel)
                    if zero_dy:
                        dy.zero_()
                    else:
                        w.zero_()
                    dx = self.assert_dx(dy, w, scale, per_channel=per_channel)
                    torch.testing.assert_close(dx, torch.zeros_like(dx), rtol=0, atol=0)

    def test_zero_scales(self) -> None:
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                dy, w, scale = self.make_inputs((3, 67, 129), per_channel=per_channel)
                scale.zero_()
                dx = self.assert_dx(dy, w, scale, per_channel=per_channel)
                torch.testing.assert_close(dx, torch.zeros_like(dx), rtol=0, atol=0)

    def test_values_only_in_out_tail(self) -> None:
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                dy = torch.zeros((3, 131), device="cuda", dtype=torch.float16)
                w = torch.zeros((5, 131), device="cuda", dtype=torch.int8)
                dy[:, -1] = torch.tensor([1.0, -0.5, 2.0],
                                         device="cuda", dtype=torch.float16)
                w[:, -1] = torch.tensor([1, -2, 3, -4, 5],
                                        device="cuda", dtype=torch.int8)
                scale = torch.full((131,) if per_channel else (1,), 0.25,
                                   device="cuda", dtype=torch.float32)
                if per_channel:
                    scale[-1] = 0.5
                self.assert_dx(dy, w, scale, per_channel=per_channel)

    def test_fp32_accumulation_before_cancellation(self) -> None:
        dy = torch.full((2, 129), 256.0, device="cuda", dtype=torch.float16)
        dy[:, 64:128] = -256.0
        dy[:, -1] = 0.25
        dy[1] *= -1
        w = torch.empty((3, 129), device="cuda", dtype=torch.int8)
        w[0] = 127
        w[1] = -128
        w[2] = 1
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                scale = torch.full((129,) if per_channel else (1,), 0.25,
                                   device="cuda", dtype=torch.float32)
                dx = self.assert_dx(dy, w, scale, per_channel=per_channel)
                expected = torch.tensor([[7.9375, -8.0, 0.0625],
                                         [-7.9375, 8.0, -0.0625]],
                                        device="cuda", dtype=torch.float16)
                torch.testing.assert_close(dx, expected, rtol=0, atol=0)

    def test_scalar_and_constant_channel_scales_agree(self) -> None:
        dy, w, _ = self.make_inputs((5, 9, 131), per_channel=True)
        scalar = torch.tensor([0.125], device="cuda", dtype=torch.float32)
        channels = scalar.repeat(131)
        per_tensor = self.assert_dx(dy, w, scalar, per_channel=False)
        per_channel = self.assert_dx(dy, w, channels, per_channel=True)
        torch.testing.assert_close(per_tensor, per_channel, rtol=0, atol=0)

    def test_non_binary_scales(self) -> None:
        dy = torch.ones((3, 129), device="cuda", dtype=torch.float16)
        dy[1] = 0.5
        w = torch.full((5, 129), 3, device="cuda", dtype=torch.int8)
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                if per_channel:
                    scale = torch.linspace(0.01, 0.05, 129, device="cuda")
                else:
                    scale = torch.tensor([0.03], device="cuda", dtype=torch.float32)
                self.assert_dx(dy, w, scale, per_channel=per_channel)

    def test_repeated_calls_switching_scale_modes(self) -> None:
        for per_channel in (False, True, False):
            with self.subTest(per_channel=per_channel):
                inputs = self.make_inputs((5, 9, 131), per_channel=per_channel)
                self.assert_dx(*inputs, per_channel=per_channel)


class TestBackwardDxInt8FusedValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        dy = torch.ones((2, 5), dtype=torch.float16)
        w = torch.ones((3, 5), dtype=torch.int8)
        scale = torch.full((5,), 0.25, dtype=torch.float32)
        with self.assertRaises(AssertionError):
            backward_dx_int8_fused(dy, w, scale)

    def test_at_least_three_distinct_configs(self) -> None:
        signatures = {
            (tuple(sorted(config.kwargs.items())), config.num_warps, config.num_stages)
            for config in _backward_dx_fused_kernel.configs
        }
        self.assertGreaterEqual(len(signatures), 3)


if __name__ == "__main__":
    unittest.main()
