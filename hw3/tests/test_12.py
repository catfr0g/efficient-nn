"""Tests for global INT8 quantization with a transposed output.

Run from the repository root with:

    python -m unittest hw3.tests.test_12
"""

import unittest
from unittest.mock import patch

import torch

from hw3.src import hw12

DENOM_MIN = 127.0 * 1e-8


def reference_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values = x.float()
    absmax = values.abs().amax().reshape(1)
    denominator = absmax.clamp_min(DENOM_MIN)
    quantized = torch.round(127.0 * (values / denominator)).to(torch.int8)
    return quantized.t(), absmax


def make_input(shape: tuple[int, int], dtype: torch.dtype, layout: str) -> torch.Tensor:
    m, n = shape
    values = (torch.arange(m * n, device="cuda").reshape(m, n) % 255 - 127)
    values = values.to(dtype) / 16
    values[-1, -1] = 8.0
    if layout == "contiguous":
        return values
    if layout == "transposed":
        x = torch.empty((n, m), device="cuda", dtype=dtype).t()
    elif layout == "row_step":
        x = torch.full((2 * m, n), 1024.0, device="cuda", dtype=dtype)[::2, :]
    elif layout == "column_step":
        x = torch.full((2 * n, m), 1024.0, device="cuda", dtype=dtype).t()[:, ::2]
    elif layout == "offset":
        storage = torch.full((m + 2, n + 5), 1024.0, device="cuda", dtype=dtype)
        x = storage[1:m + 1, 2:n + 2]
    else:
        raise ValueError(f"Unknown test layout: {layout}")
    x.copy_(values)
    return x


class _LaunchRecorder:
    """Capture the wrapper's grid for subsequent output-stride checks."""

    def __init__(self) -> None:
        self.grids = []

    def __getitem__(self, grid):
        self.grids.append(grid)

        def skip_launch(*args, **kwargs):
            pass

        return skip_launch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestQuantizeGlobalTranspose(unittest.TestCase):
    def assert_quantized(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original = x.clone()
        expected_q, expected_absmax = reference_quantize(x)
        result = hw12.quantize_global_transpose(x)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        q, absmax = result
        self.assertIsInstance(q, torch.Tensor)
        self.assertIsInstance(absmax, torch.Tensor)
        self.assertEqual(q.shape, (x.shape[1], x.shape[0]))
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(q.device, x.device)
        self.assertIn(1, q.stride())
        self.assertEqual(absmax.shape, (1,))
        self.assertEqual(absmax.dtype, torch.float32)
        self.assertEqual(absmax.device, x.device)
        torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
        torch.testing.assert_close(absmax, expected_absmax, rtol=0, atol=0)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        return q, absmax

    def test_shapes_and_dtypes(self) -> None:
        shapes = (
            (1, 1), (1, 7), (7, 1), (3, 5), (63, 65),
            (64, 128), (128, 64), (129, 127), (127, 129),
            (257, 193), (1033, 257),
        )
        for dtype in (torch.float16, torch.float32):
            for shape in shapes:
                with self.subTest(dtype=dtype, shape=shape):
                    self.assert_quantized(make_input(shape, dtype, "contiguous"))

    def test_known_transpose(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[1.0, 2.0, -8.0], [4.0, 0.0, -2.0]],
                                 device="cuda", dtype=dtype)
                q, _ = self.assert_quantized(x)
                expected = torch.tensor([[16, 64], [32, 0], [-127, -32]],
                                        device="cuda", dtype=torch.int8)
                torch.testing.assert_close(q, expected)

    def test_global_absmax_in_different_tiles(self) -> None:
        for dtype in (torch.float16, torch.float32):
            for row, col in ((0, 0), (0, 128), (128, 0), (128, 256)):
                with self.subTest(dtype=dtype, row=row, col=col):
                    x = torch.full((129, 257), 0.25, device="cuda", dtype=dtype)
                    x[row, col] = -8.0
                    self.assert_quantized(x)

    def test_rounding_including_halfway_values(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                row = torch.tensor(
                    [-127.0, -3.5, -2.75, -2.5, -1.5, -0.5, -0.25,
                     0.25, 0.5, 1.5, 2.5, 2.75, 3.5, 127.0],
                    device="cuda", dtype=dtype,
                )
                self.assert_quantized(torch.stack((row, -row)))

    def test_zeros(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                self.assert_quantized(torch.zeros(65, 129, device="cuda", dtype=dtype))

    def test_denominator_clamp_and_raw_absmax(self) -> None:
        x = torch.tensor([[-3e-8, -1e-8, 0.0, 1e-8, 3e-8]],
                         device="cuda", dtype=torch.float32)
        q, absmax = self.assert_quantized(x)
        expected = torch.tensor([[-3], [-1], [0], [1], [3]],
                                device="cuda", dtype=torch.int8)
        torch.testing.assert_close(q, expected)
        self.assertLess(absmax.item(), DENOM_MIN)

    def test_small_float16_values(self) -> None:
        x = torch.tensor([[-8.0, -4.0, 0.0, 4.0, 8.0]],
                         device="cuda", dtype=torch.float16) * (2.0 ** -24)
        q, absmax = self.assert_quantized(x)
        expected = torch.tensor([[-48], [-24], [0], [24], [48]],
                                device="cuda", dtype=torch.int8)
        torch.testing.assert_close(q, expected)
        self.assertGreater(absmax.item(), 0.0)
        self.assertLess(absmax.item(), DENOM_MIN)

    def test_large_values(self) -> None:
        for dtype, scale in ((torch.float16, 2.0 ** 14), (torch.float32, 2.0 ** 125)):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[-1.0, -0.25, 0.0], [0.25, 0.5, 1.0]],
                                 device="cuda", dtype=dtype) * scale
                self.assert_quantized(x)

    def test_input_strides(self) -> None:
        for dtype in (torch.float16, torch.float32):
            for layout in ("contiguous", "transposed", "row_step", "column_step", "offset"):
                with self.subTest(dtype=dtype, layout=layout):
                    x = make_input((65, 129), dtype, layout)
                    self.assertIn(1, x.stride())
                    self.assert_quantized(x)

    def test_repeated_calls_same_shape(self) -> None:
        for dtype in (torch.float16, torch.float32):
            x = make_input((65, 129), dtype, "contiguous")
            for factor in (1.0, 0.5, 4.0, 1.0):
                with self.subTest(dtype=dtype, factor=factor):
                    self.assert_quantized(x * factor)

    def test_kernel_output_strides(self) -> None:
        m, n = 137, 193
        kernel = hw12._quantize_global_transpose
        for dtype in (torch.float16, torch.float32):
            for input_layout in ("contiguous", "transposed"):
                x = make_input((m, n), dtype, input_layout)
                original = x.clone()
                expected, absmax = reference_quantize(x)
                inverse = absmax.clamp_min(DENOM_MIN).reciprocal()

                # Reuse the wrapper's launch layout, including a grouped 1D
                # grid when the implementation chooses that mapping.
                recorder = _LaunchRecorder()
                with patch.object(hw12, "_quantize_global_transpose", recorder):
                    hw12.quantize_global_transpose(x)
                self.assertEqual(len(recorder.grids), 1)
                grid = recorder.grids[0]

                for output_layout in ("contiguous", "transposed", "padded"):
                    with self.subTest(dtype=dtype, input_layout=input_layout,
                                      output_layout=output_layout):
                        backing = expected_backing = None
                        if output_layout == "contiguous":
                            output = torch.full((n, m), -128, device="cuda", dtype=torch.int8)
                        elif output_layout == "transposed":
                            output = torch.full((m, n), -128, device="cuda", dtype=torch.int8).t()
                        else:
                            backing = torch.full((n + 2, m + 4), -128,
                                                 device="cuda", dtype=torch.int8)
                            output = backing[1:n + 1, 2:m + 2]
                            expected_backing = backing.clone()
                            expected_backing[1:n + 1, 2:m + 2] = expected

                        self.assertIn(1, output.stride())
                        kernel[grid](
                            x, inverse, output,
                            x.stride(0), x.stride(1),
                            output.stride(0), output.stride(1),
                            m, n,
                        )
                        torch.testing.assert_close(output, expected, rtol=0, atol=0)
                        torch.testing.assert_close(x, original, rtol=0, atol=0)
                        if backing is not None:
                            torch.testing.assert_close(backing, expected_backing, rtol=0, atol=0)

    def test_invalid_dtype_rejected(self) -> None:
        for dtype in (torch.float64, torch.int32):
            with self.subTest(dtype=dtype):
                with self.assertRaises(AssertionError):
                    hw12.quantize_global_transpose(torch.ones(3, 5, device="cuda", dtype=dtype))


class TestQuantizeGlobalTransposeValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                with self.assertRaises(AssertionError):
                    hw12.quantize_global_transpose(torch.ones(3, 5, dtype=dtype))

    def test_multiple_autotune_configs(self) -> None:
        self.assertGreaterEqual(len(hw12._quantize_global_transpose.configs), 3)


if __name__ == "__main__":
    unittest.main()
