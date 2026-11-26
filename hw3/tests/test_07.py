"""Tests for Long Sum: out[i] = sum_j x[i, j].

Run from the repository root with:

    python -m unittest hw3.tests.test_07
"""

import unittest

import torch

from hw3.src.hw7 import sum_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestLongSumTriton(unittest.TestCase):
    def assert_sum(
        self, x: torch.Tensor, expected: torch.Tensor | None = None
    ) -> None:
        if expected is None:
            expected = torch.sum(x, dim=1)

        out = sum_triton(x)

        self.assertEqual(out.shape, (x.shape[0],))
        self.assertEqual(out.device, x.device)
        self.assertEqual(out.dtype, x.dtype)
        if x.dtype == torch.float32:
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
        else:
            torch.testing.assert_close(out, expected)

    def test_matrix_shapes(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(7)
        for n0, t in ((1, 129), (3, 256), (5, 257), (129, 513), (3, 4097)):
            with self.subTest(n0=n0, t=t):
                x = torch.randn(n0, t, device="cuda", generator=generator)
                self.assert_sum(x)

    def test_independent_rows(self) -> None:
        row_values = torch.tensor([-3.0, 0.0, 2.0, 7.0], device="cuda")
        x = row_values[:, None].repeat(1, 257)
        expected = torch.tensor([-771.0, 0.0, 514.0, 1799.0], device="cuda")
        self.assert_sum(x, expected)

    def test_values_after_first_tile(self) -> None:
        x = torch.zeros(3, 513, device="cuda")
        x[:, 128:] = torch.tensor([1.0, -2.0, 3.0], device="cuda")[:, None]
        expected = torch.tensor([385.0, -770.0, 1155.0], device="cuda")
        self.assert_sum(x, expected)

    def test_values_only_in_tail(self) -> None:
        x = torch.zeros(3, 259, device="cuda")
        x[:, 256:] = torch.tensor(
            [[1.0, 2.0, 4.0], [-1.0, -3.0, -5.0], [7.0, -7.0, 2.0]],
            device="cuda",
        )
        expected = torch.tensor([7.0, -9.0, 2.0], device="cuda")
        self.assert_sum(x, expected)

    def test_zeros(self) -> None:
        self.assert_sum(torch.zeros(3, 257, device="cuda"))

    def test_negative_values(self) -> None:
        x = -torch.arange(1, 3 * 257 + 1, device="cuda", dtype=torch.float32)
        self.assert_sum(x.reshape(3, 257))

    def test_mixed_signs(self) -> None:
        values = torch.tensor([1.5, -2.25, 0.0, 4.0, -3.0], device="cuda")
        row = values.repeat(103)
        self.assert_sum(torch.stack((row, -row, row.flip(0))))

    def test_float16(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(17)
        x = torch.randn(
            5, 1025, device="cuda", dtype=torch.float16, generator=generator
        )
        self.assert_sum(x)


class TestLongSumTritonValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            sum_triton(torch.ones(3, 257))


if __name__ == "__main__":
    unittest.main()
