"""Tests for global symmetric INT8 quantization.

The reference uses FP32 scaling and torch.round. All-zero inputs are expected
to produce zero quantized values and absmax == 0.

Run from the repository root with:

    python -m unittest hw3.tests.test_10
"""

import unittest

import torch

from hw3.src.hw10 import _quantize_global, quantize_global


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestQuantizeGlobal(unittest.TestCase):
    def assert_quantized(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original = x.clone()
        expected_absmax = x.abs().amax().reshape(1)
        if expected_absmax.item() == 0:
            expected_q = torch.zeros_like(x, dtype=torch.int8)
        else:
            inverse = expected_absmax.float().reshape(()).reciprocal()
            expected_q = torch.round(127.0 * (x.float() * inverse)).to(torch.int8)

        result = quantize_global(x)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        q, absmax = result
        self.assertIsInstance(q, torch.Tensor)
        self.assertIsInstance(absmax, torch.Tensor)
        self.assertEqual(q.shape, x.shape)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(q.device, x.device)
        self.assertEqual(absmax.shape, (1,))
        self.assertEqual(absmax.dtype, x.dtype)
        self.assertEqual(absmax.device, x.device)
        torch.testing.assert_close(absmax, expected_absmax, rtol=0, atol=0)
        torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        return q, absmax

    def test_lengths_and_dtypes(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(10)
        for dtype in (torch.float16, torch.float32):
            for n in (1, 7, 1023, 1024, 1025, 2047, 2048, 2049, 4099, 131071):
                with self.subTest(dtype=dtype, n=n):
                    # Exactly representable inputs and a power-of-two scale
                    # keep rounding independent of operation fusion/order.
                    x = torch.randint(
                        -127, 128, (n,), device="cuda", generator=generator
                    ).to(dtype) / 16
                    x[-1] = 8.0
                    self.assert_quantized(x)

    def test_known_values_and_rounding(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.tensor(
                    [-127.0, -2.75, -2.25, -0.75, -0.25,
                     0.0, 0.25, 0.75, 2.25, 2.75, 127.0],
                    device="cuda", dtype=dtype,
                )
                q, _ = self.assert_quantized(x)
                expected = torch.tensor(
                    [-127, -3, -2, -1, 0, 0, 0, 1, 2, 3, 127],
                    device="cuda", dtype=torch.int8,
                )
                torch.testing.assert_close(q, expected, rtol=0, atol=0)

    def test_halfway_rounding_to_even(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.tensor(
                    [-127.0, -3.5, -2.5, -1.5, -0.5,
                     0.5, 1.5, 2.5, 3.5, 127.0],
                    device="cuda", dtype=dtype,
                )
                q, _ = self.assert_quantized(x)
                expected = torch.tensor(
                    [-127, -4, -2, -2, 0, 0, 2, 2, 4, 127],
                    device="cuda", dtype=torch.int8,
                )
                torch.testing.assert_close(q, expected, rtol=0, atol=0)

    def test_absmax_is_global(self) -> None:
        for dtype in (torch.float16, torch.float32):
            for position in (0, 1023, 1024, 2047, 2048, 4098):
                with self.subTest(dtype=dtype, position=position):
                    x = torch.full((4099,), 0.25, device="cuda", dtype=dtype)
                    x[1024] = 2.0
                    x[position] = -8.0
                    self.assert_quantized(x)

    def test_negative_values(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.tensor([-3.0, -2.0, -1.0, -0.25, 0.0],
                                 device="cuda", dtype=dtype)
                self.assert_quantized(x)

    def test_constant_values(self) -> None:
        for dtype in (torch.float16, torch.float32):
            for value in (-4.0, 4.0):
                with self.subTest(dtype=dtype, value=value):
                    x = torch.full((2051,), value, device="cuda", dtype=dtype)
                    self.assert_quantized(x)

    def test_shape_preserved(self) -> None:
        for dtype in (torch.float16, torch.float32):
            for shape in ((), (3, 17), (2, 3, 171)):
                with self.subTest(dtype=dtype, shape=shape):
                    n = torch.Size(shape).numel()
                    x = (torch.arange(n, device="cuda") % 255 - 127).to(dtype) / 16
                    x[-1] = 8.0
                    self.assert_quantized(x.reshape(shape))

    def test_all_zeros(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                self.assert_quantized(torch.zeros(2051, device="cuda", dtype=dtype))

    def test_small_float16_values(self) -> None:
        x = torch.tensor([-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0],
                         device="cuda", dtype=torch.float16) * (2.0 ** -20)
        self.assert_quantized(x)

    def test_large_values(self) -> None:
        for dtype, scale in ((torch.float16, 2.0 ** 14), (torch.float32, 2.0 ** 125)):
            with self.subTest(dtype=dtype):
                x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0],
                                 device="cuda", dtype=dtype) * scale
                self.assert_quantized(x)

    def test_repeated_calls_same_length(self) -> None:
        for dtype in (torch.float16, torch.float32):
            x = (torch.arange(2051, device="cuda") % 255 - 127).to(dtype) / 16
            x[-1] = 8.0
            for factor in (1.0, 0.5, 4.0, 1.0):
                with self.subTest(dtype=dtype, factor=factor):
                    self.assert_quantized(x * factor)

    def test_invalid_dtype_rejected(self) -> None:
        for dtype in (torch.float64, torch.bfloat16, torch.int32):
            with self.subTest(dtype=dtype):
                with self.assertRaises(AssertionError):
                    quantize_global(torch.ones(7, device="cuda", dtype=dtype))


class TestQuantizeGlobalValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                with self.assertRaises(AssertionError):
                    quantize_global(torch.ones(7, dtype=dtype))

    def test_multiple_autotune_configs(self) -> None:
        self.assertGreaterEqual(len(_quantize_global.configs), 2)


if __name__ == "__main__":
    unittest.main()
