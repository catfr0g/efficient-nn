"""Tests for the fused outer multiplication + ReLU kernel in hw5.

Run from the repository root with:

    python -m unittest hw3.tests.test_05
"""

import unittest

import torch

from hw3.src.hw5 import mul_relu_block_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestMulReluBlockTriton(unittest.TestCase):
    def assert_mul_relu(self, n0: int, n1: int, dtype: torch.dtype = torch.float32) -> None:
        x = torch.arange(n0, device="cuda", dtype=dtype) - n0 // 2
        y = 2 * torch.arange(n1, device="cuda", dtype=dtype) - n1

        z = mul_relu_block_triton(x, y)

        expected = torch.clamp(y[:, None] * x[None, :], min=0)
        torch.testing.assert_close(z, expected)
        self.assertEqual(z.shape, (n1, n0))
        self.assertEqual(z.device, x.device)
        self.assertEqual(z.dtype, x.dtype)

    def test_partial_blocks(self) -> None:
        for n0, n1 in ((129, 129), (255, 257), (257, 255)):
            with self.subTest(n0=n0, n1=n1):
                self.assert_mul_relu(n0, n1)

    def test_full_blocks(self) -> None:
        self.assert_mul_relu(128, 128)

    def test_short_vectors(self) -> None:
        for n0, n1 in ((1, 1), (7, 3), (128, 129), (129, 128)):
            with self.subTest(n0=n0, n1=n1):
                self.assert_mul_relu(n0, n1)

    def test_float16(self) -> None:
        self.assert_mul_relu(129, 257, torch.float16)

    def test_all_positive_no_clamping(self) -> None:
        x = torch.arange(137, device="cuda", dtype=torch.float32) + 1
        y = torch.arange(65, device="cuda", dtype=torch.float32) + 1

        z = mul_relu_block_triton(x, y)

        torch.testing.assert_close(z, y[:, None] * x[None, :])

    def test_opposite_signs_all_clamped(self) -> None:
        x = -torch.arange(137, device="cuda", dtype=torch.float32)
        y = torch.arange(65, device="cuda", dtype=torch.float32) + 1

        z = mul_relu_block_triton(x, y)

        self.assertTrue(torch.all(z == 0))

    def test_zeros(self) -> None:
        x = torch.zeros(137, device="cuda")
        y = torch.zeros(65, device="cuda")

        z = mul_relu_block_triton(x, y)

        self.assertTrue(torch.all(z == 0))


class TestMulReluBlockTritonValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            mul_relu_block_triton(torch.ones(129), torch.ones(257))


if __name__ == "__main__":
    unittest.main()
