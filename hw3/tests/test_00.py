"""Проверки sum2_triton.

Запуск из корня репозитория:

    python hw3/tests/test_00.py
    python -m unittest hw3.tests.test_00
"""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hw3.src.hw00 import sum2_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA недоступна")
class TestSum2Triton(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda")

    def assert_sum(self, x: torch.Tensor, y: torch.Tensor) -> None:
        z = sum2_triton(x, y)
        torch.testing.assert_close(z, x + y)
        self.assertEqual(z.device, x.device)
        self.assertEqual(z.dtype, x.dtype)
        self.assertEqual(z.shape, x.shape)

    def test_scalars(self) -> None:
        pairs = [
            (1.0, 2.0),
            (0.0, 0.0),
            (-1.5, 2.5),
            (1.0e6, -1.0e6),
        ]
        for a, b in pairs:
            with self.subTest(a=a, b=b):
                self.assert_sum(
                    torch.tensor(a, device=self.device),
                    torch.tensor(b, device=self.device),
                )

    def test_single_element_shapes(self) -> None:
        shapes = [(), (1,), (1, 1)]
        for shape in shapes:
            with self.subTest(shape=shape):
                self.assert_sum(
                    torch.full(shape, 3.0, device=self.device),
                    torch.full(shape, 4.0, device=self.device),
                )

    def test_float16(self) -> None:
        self.assert_sum(
            torch.tensor(1.5, device=self.device, dtype=torch.float16),
            torch.tensor(2.5, device=self.device, dtype=torch.float16),
        )

    def test_random_scalars(self) -> None:
        torch.manual_seed(0)
        for i in range(8):
            with self.subTest(i=i):
                self.assert_sum(
                    torch.randn((), device=self.device),
                    torch.randn((), device=self.device),
                )

    def test_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            sum2_triton(torch.tensor(1.0), torch.tensor(2.0))

    def test_mixed_device_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            sum2_triton(torch.tensor(1.0, device=self.device), torch.tensor(2.0))

    def test_non_scalar_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            sum2_triton(torch.ones(2, device=self.device), torch.ones(2, device=self.device))

    def test_empty_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            sum2_triton(torch.empty(0, device=self.device), torch.tensor(1.0, device=self.device))


if __name__ == "__main__":
    unittest.main()
