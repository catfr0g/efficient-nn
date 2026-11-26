"""Tests for the backward pass of the fused outer multiplication + ReLU kernel in hw6.

Run from the repository root with:

    python -m unittest hw3.tests.test_06
"""

import unittest

import torch

from hw3.src.hw6 import mul_relu_block_back_triton


def reference_dx(x: torch.Tensor, y: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    """dx[j] = sum_i 1[x[j] * y[i] > 0] * y[i] * dz[i, j]."""
    relu_mask = (x[None, :] * y[:, None]) > 0
    return torch.sum(dz * relu_mask * y[:, None], dim=0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestMulReluBlockBackTriton(unittest.TestCase):
    def assert_back(self, n0: int, n1: int, dtype: torch.dtype = torch.float32) -> None:
        x = torch.arange(n0, device="cuda", dtype=dtype) - n0 // 2
        y = 2 * torch.arange(n1, device="cuda", dtype=dtype) - n1
        dz = torch.randn(n1, n0, device="cuda", dtype=dtype)

        dx = mul_relu_block_back_triton(x, y, dz)

        torch.testing.assert_close(dx, reference_dx(x, y, dz), rtol=2e-2, atol=2e-2)
        self.assertEqual(dx.shape, (n0,))
        self.assertEqual(dx.device, x.device)
        self.assertEqual(dx.dtype, x.dtype)

    def test_partial_blocks(self) -> None:
        for n0, n1 in ((129, 129), (255, 257), (257, 255)):
            with self.subTest(n0=n0, n1=n1):
                self.assert_back(n0, n1)

    def test_full_blocks(self) -> None:
        self.assert_back(128, 128)

    def test_short_vectors(self) -> None:
        for n0, n1 in ((1, 1), (7, 3), (128, 129), (129, 128)):
            with self.subTest(n0=n0, n1=n1):
                self.assert_back(n0, n1)

    def test_float16(self) -> None:
        self.assert_back(129, 257, torch.float16)

    def test_zero_crossings_excluded(self) -> None:
        # x[j] == 0 makes x[j] * y[i] == 0 for every i, so the ReLU mask is
        # strictly "> 0" and dx at those columns must be exactly zero.
        x = torch.zeros(137, device="cuda")
        y = torch.randn(65, device="cuda")
        dz = torch.randn(65, 137, device="cuda")

        self.assertTrue(torch.all(mul_relu_block_back_triton(x, y, dz) == 0))

    def test_accumulation_over_rows(self) -> None:
        # Many rows (N1 > B1) force partial sums from several row blocks to
        # accumulate into the same dx columns.
        n0, n1 = 257, 600
        x = torch.randn(n0, device="cuda")
        y = torch.randn(n1, device="cuda")
        dz = torch.randn(n1, n0, device="cuda")

        torch.testing.assert_close(
            mul_relu_block_back_triton(x, y, dz),
            reference_dx(x, y, dz),
            rtol=2e-2,
            atol=2e-2,
        )


class TestMulReluBlockBackTritonValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        dz = torch.randn(3, 7)

        with self.assertRaises(AssertionError):
            mul_relu_block_back_triton(torch.ones(7), torch.ones(3), dz)

    def test_dz_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            mul_relu_block_back_triton(
                torch.ones(7, device="cuda"),
                torch.ones(3, device="cuda"),
                torch.randn(3, 7),
            )


if __name__ == "__main__":
    unittest.main()
