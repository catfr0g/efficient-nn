"""Tests for per-row symmetric INT8 quantization.

The reference uses torch.round (ties to even) in higher precision. Zero rows
are expected to produce Q == 0 and absmax == 0; that case is undefined by the
division formula alone. Inputs are finite, nonempty, 2D and contiguous.

Run from the repository root with:

    python -m unittest hw3.tests.test_11
"""

import unittest

import torch

from hw3.src.hw11 import _quantize_rowwise, quantize_rowwise


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestQuantizeRowwise(unittest.TestCase):
    def assert_quantized(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original = x.clone()
        values = x.double()
        maxima = values.abs().amax(dim=1)
        denominator = torch.where(maxima > 0, maxima, torch.ones_like(maxima))
        expected_q = torch.round(127.0 * values / denominator[:, None]).to(torch.int8)
        expected_maxima = maxima.to(torch.float16)

        result = quantize_rowwise(x)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        q, absmaxs = result
        self.assertIsInstance(q, torch.Tensor)
        self.assertIsInstance(absmaxs, torch.Tensor)
        self.assertEqual(q.shape, x.shape)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(q.device, x.device)
        self.assertEqual(absmaxs.shape, (x.shape[0],))
        self.assertEqual(absmaxs.dtype, torch.float16)
        self.assertEqual(absmaxs.device, x.device)
        torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
        torch.testing.assert_close(absmaxs, expected_maxima, rtol=0, atol=0)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        return q, absmaxs

    def test_shapes_and_dtypes(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(11)
        shapes = (
            (1, 1), (3, 7), (5, 31), (5, 32), (5, 33),
            (3, 127), (3, 128), (3, 129), (33, 257),
            (129, 513), (3, 1025), (2, 4097),
        )
        for dtype in (torch.float16, torch.float32):
            for shape in shapes:
                with self.subTest(dtype=dtype, shape=shape):
                    # Representable values and power-of-two maxima avoid
                    # accidental rounding-boundary differences in random data.
                    x = torch.randint(
                        -127, 128, shape, device="cuda", generator=generator
                    ).to(dtype) / 16
                    x[:, -1] = 8.0
                    self.assert_quantized(x)

    def test_independent_row_scales(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                row = torch.tensor([-1.0, -0.5, 0.0, 0.25, 1.0],
                                   device="cuda", dtype=dtype)
                scales = torch.tensor([1.0, 8.0, 0.125], device="cuda", dtype=dtype)
                q, absmaxs = self.assert_quantized(scales[:, None] * row[None, :])
                expected_row = torch.tensor([-127, -64, 0, 32, 127],
                                            device="cuda", dtype=torch.int8)
                torch.testing.assert_close(q, expected_row.repeat(3, 1))
                torch.testing.assert_close(absmaxs, scales.half())

    def test_known_values_and_rounding(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                row = torch.tensor(
                    [-127.0, -2.75, -2.25, -0.75, -0.25,
                     0.0, 0.25, 0.75, 2.25, 2.75, 127.0],
                    device="cuda", dtype=dtype,
                )
                q, _ = self.assert_quantized(torch.stack((row, -row)))
                expected = torch.tensor(
                    [-127, -3, -2, -1, 0, 0, 0, 1, 2, 3, 127],
                    device="cuda", dtype=torch.int8,
                )
                torch.testing.assert_close(q, torch.stack((expected, -expected)))

    def test_halfway_rounding_to_even(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                row = torch.tensor(
                    [-127.0, -3.5, -2.5, -1.5, -0.5,
                     0.5, 1.5, 2.5, 3.5, 127.0],
                    device="cuda", dtype=dtype,
                )
                q, _ = self.assert_quantized(row[None, :])
                expected = torch.tensor(
                    [[-127, -4, -2, -2, 0, 0, 2, 2, 4, 127]],
                    device="cuda", dtype=torch.int8,
                )
                torch.testing.assert_close(q, expected)

    def test_maxima_at_different_columns(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.full((3, 129), 0.25, device="cuda", dtype=dtype)
                x[0, 0] = -2.0
                x[1, -1] = 4.0
                x[2, 64] = -8.0
                self.assert_quantized(x)

    def test_negative_and_constant_rows(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.tensor(
                    [[-4.0, -2.0, -1.0, -0.5, -0.25],
                     [-3.0, -3.0, -3.0, -3.0, -3.0],
                     [2.0, 2.0, 2.0, 2.0, 2.0]],
                    device="cuda", dtype=dtype,
                )
                self.assert_quantized(x)

    def test_zero_rows_among_nonzero_rows(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.zeros(5, 129, device="cuda", dtype=dtype)
                x[1] = 2.0
                x[3] = -4.0
                self.assert_quantized(x)

    def test_all_zeros(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                self.assert_quantized(torch.zeros(3, 33, device="cuda", dtype=dtype))

    def test_small_maxima_without_clamp(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                row = torch.tensor([-1.0, -0.25, 0.0, 0.25, 1.0],
                                   device="cuda", dtype=dtype)
                scales = torch.tensor([2.0 ** -20, 2.0 ** -10, 0.25],
                                      device="cuda", dtype=dtype)
                self.assert_quantized(scales[:, None] * row[None, :])

    def test_fp32_maximum_before_fp16_storage(self) -> None:
        maximum = 1.0003
        value = maximum * 63.49 / 127.0
        x = torch.tensor([[maximum, value, -value]], device="cuda")
        q, absmaxs = self.assert_quantized(x)
        torch.testing.assert_close(
            q, torch.tensor([[127, 63, -63]], device="cuda", dtype=torch.int8)
        )
        torch.testing.assert_close(absmaxs, torch.ones_like(absmaxs))

    def test_fp32_maxima_below_fp16_range(self) -> None:
        row = torch.tensor([-1.0, -0.25, 0.0, 0.25, 1.0], device="cuda")
        x = row[None, :] * (2.0 ** -30)
        q, absmaxs = self.assert_quantized(x)
        torch.testing.assert_close(absmaxs, torch.zeros_like(absmaxs))
        torch.testing.assert_close(
            q, torch.tensor([[-127, -32, 0, 32, 127]], device="cuda", dtype=torch.int8)
        )

    def test_large_values(self) -> None:
        for dtype, scale in ((torch.float16, 2.0 ** 14), (torch.float32, 2.0 ** 125)):
            with self.subTest(dtype=dtype):
                row = torch.tensor([-1.0, -0.25, 0.0, 0.25, 1.0],
                                   device="cuda", dtype=dtype)
                self.assert_quantized(torch.stack((row, -row)) * scale)

    def test_repeated_calls_same_shape(self) -> None:
        for dtype in (torch.float16, torch.float32):
            row = (torch.arange(129, device="cuda") % 127 - 63).to(dtype) / 16
            row[-1] = 4.0
            for scales in ((1.0, 2.0, 0.5), (8.0, 0.25, 4.0), (1.0, 2.0, 0.5)):
                with self.subTest(dtype=dtype, scales=scales):
                    factors = torch.tensor(scales, device="cuda", dtype=dtype)
                    self.assert_quantized(factors[:, None] * row[None, :])


class TestQuantizeRowwiseValidation(unittest.TestCase):
    def test_multiple_autotune_configs(self) -> None:
        self.assertGreaterEqual(len(_quantize_rowwise.configs), 3)


if __name__ == "__main__":
    unittest.main()
