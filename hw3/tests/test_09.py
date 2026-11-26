"""Tests for scalar FlashAttention with q, k, v and out shaped (T,).

Each q[i] is a separate scalar query over the shared keys and values:
out[i] = sum_j softmax_j(q[i] * k[j]) * v[j].

Run from the repository root with:

    python -m unittest hw3.tests.test_09
"""

import unittest

import torch

from hw3.src.hw9 import flashatt_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestFlashAttTriton(unittest.TestCase):
    def assert_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        out = flashatt_triton(q, k, v)

        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(out.device, q.device)
        self.assertEqual(out.dtype, q.dtype)
        self.assertTrue(torch.isfinite(out).all().item())

        # Use higher precision and batches of queries so the reference does
        # not allocate a full (T, T) matrix for long sequences.
        queries, keys, values = q.double(), k.double(), v.double()
        expected = torch.empty_like(q)
        for start in range(0, q.numel(), 64):
            scores = queries[start : start + 64, None] * keys[None, :]
            weights = torch.softmax(scores, dim=1)
            expected[start : start + 64] = (weights * values[None, :]).sum(dim=1)

        if q.dtype == torch.float16:
            torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-4)
        else:
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
        return out

    def test_lengths(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(9)
        for t in (1, 7, 127, 128, 129, 255, 256, 257, 513, 4097):
            with self.subTest(t=t):
                q, k, v = torch.randn(3, t, device="cuda", generator=generator)
                self.assert_attention(q, k, v)

    def test_distinct_queries(self) -> None:
        q = torch.tensor([-1000.0, -1.0, 0.0, 0.5, 1.0, 2.0, 1000.0], device="cuda")
        k = torch.linspace(-3.0, 3.0, 7, device="cuda")
        v = torch.tensor([-4.0, 2.0, 5.0, -3.0, 7.0, -2.0, 8.0], device="cuda")
        out = self.assert_attention(q, k, v)
        torch.testing.assert_close(out[0], v[0])
        torch.testing.assert_close(out[2], v.mean())
        torch.testing.assert_close(out[-1], v[-1])

    def test_zero_scores_equal_mean_value(self) -> None:
        values = torch.linspace(-3.0, 5.0, 257, device="cuda")
        nonzero = torch.linspace(-2.0, 2.0, 257, device="cuda")
        zeros = torch.zeros_like(nonzero)
        for q, k in ((zeros, nonzero), (nonzero, zeros)):
            with self.subTest(zero_query=q is zeros):
                out = self.assert_attention(q, k, values)
                torch.testing.assert_close(out, values.mean().expand_as(out))

    def test_constant_values(self) -> None:
        q = torch.linspace(-2.0, 3.0, 257, device="cuda")
        k = torch.linspace(4.0, -1.0, 257, device="cuda")
        v = torch.full_like(q, -3.5)
        out = self.assert_attention(q, k, v)
        torch.testing.assert_close(out, v)

    def test_zero_values(self) -> None:
        q = torch.linspace(-2.0, 3.0, 257, device="cuda")
        k = q.flip(0)
        self.assert_attention(q, k, torch.zeros_like(q))

    def test_natural_exponential(self) -> None:
        # Using exp2(scores) without LOG2E gives different attention weights.
        q = torch.ones(257, device="cuda")
        k = torch.linspace(-2.0, 2.0, 257, device="cuda")
        v = torch.linspace(-3.0, 5.0, 257, device="cuda")
        self.assert_attention(q, k, v)

    def test_tail_normalization(self) -> None:
        for t in (129, 259):
            with self.subTest(t=t):
                q = torch.ones(t, device="cuda")
                k = torch.zeros_like(q)
                v = torch.zeros_like(q)
                v[-1] = t
                out = self.assert_attention(q, k, v)
                torch.testing.assert_close(out, torch.ones_like(out))

    def test_maximum_in_later_tiles(self) -> None:
        q = torch.ones(513, device="cuda")
        for position in (0, 128, 256, 512):
            with self.subTest(position=position):
                k = torch.full_like(q, -1000.0)
                v = torch.full_like(q, -5.0)
                k[position] = 1000.0
                v[position] = 7.0
                self.assert_attention(q, k, v)

    def test_running_max_renormalization(self) -> None:
        q = torch.ones(513, device="cuda")
        k = torch.tensor([0.0, 6.0, 12.0, 18.0, 24.0], device="cuda")
        v = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0], device="cuda")
        self.assert_attention(
            q, k.repeat_interleave(128)[:513], v.repeat_interleave(128)[:513]
        )

    def test_score_shift_invariance(self) -> None:
        q = torch.ones(257, device="cuda")
        k = torch.arange(257, device="cuda", dtype=torch.float32) / 32 - 4
        v = torch.linspace(-3.0, 5.0, 257, device="cuda")
        baseline = self.assert_attention(q, k, v)
        for shift in (-1000.0, 1000.0):
            with self.subTest(shift=shift):
                out = self.assert_attention(q, k + shift, v)
                torch.testing.assert_close(out, baseline, rtol=1e-4, atol=1e-5)

    def test_float16(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(19)
        q, k, v = torch.randn(
            3, 1025, device="cuda", dtype=torch.float16, generator=generator
        )
        self.assert_attention(q, k, v)

    def test_float16_large_products(self) -> None:
        q = torch.full((257,), 300.0, device="cuda", dtype=torch.float16)
        k = torch.linspace(299.0, 301.0, 257, device="cuda", dtype=torch.float16)
        v = torch.linspace(-2.0, 3.0, 257, device="cuda", dtype=torch.float16)
        self.assert_attention(q, k, v)

    def test_each_cpu_input_rejected(self) -> None:
        gpu = torch.ones(129, device="cuda")
        cpu = torch.ones(129)
        for index in range(3):
            with self.subTest(cpu_input=index):
                inputs = [gpu, gpu, gpu]
                inputs[index] = cpu
                with self.assertRaises(AssertionError):
                    flashatt_triton(*inputs)


class TestFlashAttTritonValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        x = torch.ones(129)
        with self.assertRaises(AssertionError):
            flashatt_triton(x, x, x)


if __name__ == "__main__":
    unittest.main()
