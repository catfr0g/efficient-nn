"""Проверки add_triton: z[i] = const_val + x[i].

Запуск из корня репозитория:

    python hw3/tests/test_01.py
    python -m unittest hw3.tests.test_01
"""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hw3.src.hw1 import add_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA недоступна")
class TestAddTriton(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda")

    def assert_add(self, x: torch.Tensor, const_val: int) -> None:
        z = add_triton(x, const_val)
        torch.testing.assert_close(z, x + const_val)
        self.assertEqual(z.device, x.device)
        self.assertEqual(z.dtype, x.dtype)
        self.assertEqual(z.shape, x.shape)

    def test_formula(self) -> None:
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
        self.assert_add(x, 10)

    def test_constants(self) -> None:
        x = torch.arange(8, device=self.device, dtype=torch.float32)
        for const in (0, 1, -3, 17):
            with self.subTest(const=const):
                self.assert_add(x, const)

    def test_lengths(self) -> None:
        # tl.arange без маски требует степень двойки, а блок по условию равен N.
        for n in (1, 2, 4, 16, 128):
            with self.subTest(n=n):
                self.assert_add(torch.randn(n, device=self.device), 5)

    def test_negative_values(self) -> None:
        x = torch.tensor([-2.5, 0.0, 3.25, -10.0], device=self.device)
        self.assert_add(x, -4)

    def test_float16(self) -> None:
        x = torch.tensor([1.5, -2.0, 0.0, 4.0], device=self.device, dtype=torch.float16)
        self.assert_add(x, 2)

    def test_shape_preserved(self) -> None:
        x = torch.randn(2, 8, device=self.device)
        self.assert_add(x, 1)

    def test_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            add_triton(torch.ones(4), 1)


if __name__ == "__main__":
    unittest.main()
