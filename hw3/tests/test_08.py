"""Tests for Long Softmax: out = softmax(x, dim=1).

Run from the repository root with:

    python -m unittest hw3.tests.test_08
"""

import unittest

import torch

from hw3.src.hw8 import softmax_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestLongSoftmaxTriton(unittest.TestCase):
    def assert_softmax(self, x: torch.Tensor) -> torch.Tensor:
        expected = torch.softmax(x, dim=1)
        out = softmax_triton(x)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.device, x.device)
        self.assertEqual(out.dtype, x.dtype)
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertTrue((out >= 0).all().item())
        if x.dtype == torch.float32:
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-7)
        else:
            torch.testing.assert_close(out, expected)

        row_sums = out.float().sum(dim=1)
        tolerance = 1e-3 if x.dtype == torch.float16 else 1e-5
        torch.testing.assert_close(
            row_sums, torch.ones_like(row_sums), rtol=0.0, atol=tolerance
        )
        return out

    def test_matrix_shapes(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(8)
        for n0, t in ((1, 129), (3, 256), (5, 257), (129, 513), (3, 4097)):
            with self.subTest(n0=n0, t=t):
                x = torch.randn(n0, t, device="cuda", generator=generator)
                self.assert_softmax(x)

    def test_uniform_rows(self) -> None:
        row_values = torch.tensor([-7.0, 0.0, 9.0], device="cuda")
        x = row_values[:, None].repeat(1, 257)
        out = self.assert_softmax(x)
        torch.testing.assert_close(out, torch.full_like(x, 1.0 / 257))

    def test_large_positive_values(self) -> None:
        row = 1000.0 + torch.linspace(-4.0, 4.0, 257, device="cuda")
        self.assert_softmax(torch.stack((row, row.flip(0), row.roll(128))))

    def test_large_negative_values(self) -> None:
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype):
                row = -1000.0 + torch.linspace(
                    -4.0, 4.0, 257, device="cuda", dtype=dtype
                )
                self.assert_softmax(torch.stack((row, row.flip(0))))

    def test_maximum_in_later_tiles(self) -> None:
        x = torch.full((3, 513), -1000.0, device="cuda")
        x[0, 128] = 1000.0
        x[1, 256] = 1000.0
        x[2, 512] = 1000.0
        self.assert_softmax(x)

    def test_tail_contributes_to_denominator(self) -> None:
        x = torch.zeros(3, 259, device="cuda")
        x[:, 256:] = torch.tensor(
            [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0], [4.0, -4.0, 0.0]],
            device="cuda",
        )
        self.assert_softmax(x)

    def test_shift_invariance(self) -> None:
        row = (torch.arange(257, device="cuda", dtype=torch.float32) % 65) / 8 - 4
        x = torch.stack((row, row.roll(90), -row))
        shifts = torch.tensor([1000.0, -1000.0, 32.0], device="cuda")[:, None]
        out = self.assert_softmax(x)
        shifted_out = self.assert_softmax(x + shifts)
        torch.testing.assert_close(out, shifted_out, rtol=1e-5, atol=1e-7)

    def test_float16(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(18)
        x = torch.randn(
            5, 1025, device="cuda", dtype=torch.float16, generator=generator
        )
        self.assert_softmax(x)


class TestLongSoftmaxTritonValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            softmax_triton(torch.ones(3, 257))


if __name__ == "__main__":
    unittest.main()
