"""Checks for tiled BF16 training. Run ./autoresearch.sh test."""

import unittest

import torch

from rdna2 import BF16Linear, bf16_linear


class BF16TrainingTests(unittest.TestCase):
    def test_exact_autocast_gradients(self):
        # Signed unit inputs keep all sums exactly representable. Distinct
        # dimensions catch layout errors. Compare to independent CPU math.
        rng = torch.Generator().manual_seed(1769)
        x, w, b, dy = [torch.randint(-1, 2, shape, generator=rng).float()
                       for shape in [(128, 64), (192, 64), (192,), (128, 192)]]
        expected = [x @ w.T + b, dy @ w, dy.T @ x, dy.sum(0)]
        with torch.cuda.stream(torch.cuda.Stream()):
            args = [t.cuda().requires_grad_() for t in (x, w, b)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = bf16_linear(*args)
            self.assertEqual(y.dtype, torch.bfloat16)
            grads = torch.autograd.grad(y, args, dy.bfloat16().cuda())
            for g in grads:
                self.assertEqual(g.dtype, torch.float32)
            for value, ref in zip((y, *grads), expected, strict=True):
                torch.testing.assert_close(value.float().cpu(), ref, rtol=0, atol=0)

    def test_layouts_and_requested_gradients(self):
        rng = torch.Generator().manual_seed(792)
        x, w, dy = [torch.randn(shape, generator=rng).bfloat16().cuda().T
                    for shape in [(128, 192), (128, 320), (320, 192)]]
        for need_x, need_w in [(True, True), (True, False), (False, True)]:
            with self.subTest(need_x=need_x, need_w=need_w):
                x.requires_grad_(need_x)
                w.requires_grad_(need_w)
                leaves = tuple(t for t in (x, w) if t.requires_grad)
                values = []
                for impl in ("copy", "direct"):
                    y = bf16_linear(x, w, backward_impl=impl)
                    values.append(torch.autograd.grad(y, leaves, dy))
                torch.testing.assert_close(values[1], values[0], rtol=0, atol=0)

    def test_bias_rounding_and_range(self):
        x = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda")
        w = torch.zeros_like(x)
        x[:, 0], w[:, 0] = 2.0**40, 2.0**-40
        bias = x.new_zeros(64, requires_grad=True)
        with torch.no_grad():
            bias[1] = 1 / 256
            bias[2] = 3 / 256
        y = bf16_linear(x.requires_grad_(), w.requires_grad_(), bias)
        expect = y.new_tensor([1, 1, 1 + 1 / 64]).expand(64, 3)
        torch.testing.assert_close(y[:, :3], expect, rtol=0, atol=0)
        y.sum().backward()  # zero-stride upstream gradient
        for g, value in [(x.grad[:, 0], 64 * 2.0**-40), (w.grad[:, 0], 64 * 2.0**40),
                         (bias.grad, 64.0)]:
            torch.testing.assert_close(g, torch.full_like(g, value), atol=0, rtol=0)

    def test_autocast_parameter_update(self):
        layer = BF16Linear(64, 128, bias=False, device="cuda")
        opt = torch.optim.AdamW(layer.parameters(), lr=1e-3)
        x = torch.ones((64, 64), device="cuda")
        old = layer.weight.detach().clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = layer(x).float().square().mean()
        loss.backward()
        opt.step()
        self.assertFalse(torch.equal(old, layer.weight))
        for key in ("exp_avg", "exp_avg_sq"):
            moment = opt.state[layer.weight][key]
            self.assertEqual(moment.dtype, torch.float32)
            self.assertTrue(torch.isfinite(moment).all().item())
            self.assertGreater(torch.count_nonzero(moment).item(), 0)

    def test_invalid_operands(self):
        x = torch.ones((64, 64), dtype=torch.bfloat16, device="cuda")
        shifted = x.new_zeros(4097)[1:].view(64, 64)
        for t in (x[:32], x[:, :-1], x.cpu(), x.float(), shifted):
            with self.assertRaises(ValueError):
                bf16_linear(t, x)
        with self.assertRaises(ValueError):
            bf16_linear(x, x, x[0, :-1])
        with self.assertRaises(ValueError):
            bf16_linear(x, x, backward_impl="missing")
