"""Run with ./autoresearch.sh test. No external test framework required."""

import unittest

import torch

from rdna2 import VARIANTS, fp16_linear, linear


class LinearTests(unittest.TestCase):
    @torch.inference_mode()
    def test_exact_products_and_output_bounds(self):
        # Integer sums fit exactly in FP32, irrespective of the reduction order.
        rng = torch.Generator().manual_seed(1769)
        for variant, width in VARIANTS.items():
            if variant.startswith("wave"):
                shapes = [(1, 5 * width, 8), (8, 7 * width, 264), (24, 9 * width, 4088)]
            else:
                shapes = [(width, 64, 32), (2 * width, 192, 160)]
            for m, n, k in shapes:
                with self.subTest(variant=variant, shape=(m, n, k)):
                    x = torch.randint(-6, 7, (m, k), generator=rng).float()
                    w = torch.randint(-6, 7, (n, k), generator=rng).float()
                    ref = (x @ w.T).bfloat16()
                    buf = torch.full((m * n + 2,), -1.0, device="cuda", dtype=torch.bfloat16)
                    out = buf[1:-1].view(m, n)
                    result = linear(x.bfloat16().cuda(), w.bfloat16().cuda(), out=out, variant=variant)
                    self.assertIs(result, out)
                    self.assertTrue(torch.equal(out.cpu(), ref))
                    self.assertEqual(buf[0].item(), -1)
                    self.assertEqual(buf[-1].item(), -1)

    @torch.inference_mode()
    def test_exponents_and_rounding_on_nondefault_stream(self):
        # FP16 would overflow 2^40 and underflow 2^-40. The final two sums
        # are exactly halfway between BF16 values and must round to even.
        stream = torch.cuda.Stream()
        for variant in VARIANTS:
            with self.subTest(variant=variant), torch.cuda.stream(stream):
                x = torch.zeros((64, 64), device="cuda", dtype=torch.bfloat16)
                w = torch.zeros_like(x)
                x[:, 0] = 2.0**40
                x[:, 1] = 1.0
                w[:, 0] = 2.0**-40
                w[1, 1] = 1 / 256
                w[2, 1] = 3 / 256
                result = linear(x, w, variant=variant)[:, :3].cpu()
                expected = torch.tensor([1, 1, 1 + 1 / 64], dtype=torch.bfloat16)
                self.assertTrue(torch.equal(result, expected.expand_as(result)))

    def test_invalid_inputs(self):
        x = torch.zeros((8, 8), device="cuda", dtype=torch.bfloat16)
        misaligned = x.new_zeros((65,))[1:].view(8, 8)
        for invalid in (x.float(), x.T, x[:2], x[:, :-1], misaligned, x.cpu()):
            with self.assertRaises(ValueError):
                linear(invalid, x)
        with self.assertRaises(ValueError):
            linear(x, x, out=x)
        with self.assertRaises(ValueError):
            linear(x, x, variant="tile32")
        with self.assertRaises(ValueError):
            linear(x, x.requires_grad_())

    @torch.inference_mode()
    def test_auto(self):
        for m, n in [(1, 512), (8, 8192), (32, 256), (128, 128), (512, 64)]:
            x = torch.ones((m, 64), dtype=torch.bfloat16, device="cuda")
            w = x.new_ones((n, 64))
            result = linear(x, w)
            self.assertEqual(result.shape, (m, n))
            self.assertTrue(torch.all(result == 64).item())


class FP16TrainingTests(unittest.TestCase):
    def test_exact_input_weight_and_bias_gradients(self):
        # Distinct M, N and K catch transpose mistakes. All partial sums fit in FP16.
        rng = torch.Generator().manual_seed(1769)
        x, w, b, dy = [torch.randint(-2, 3, shape, generator=rng).float()
                       for shape in [(128, 64), (192, 64), (192,), (128, 192)]]
        expected = [x @ w.T + b, dy @ w, dy.T @ x, dy.sum(0)]
        for amp in (False, True):
            with self.subTest(amp=amp), torch.cuda.stream(torch.cuda.Stream()):
                dtype = torch.float32 if amp else torch.float16
                inputs = [t.to(device="cuda", dtype=dtype).requires_grad_() for t in (x, w, b)]
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    y = fp16_linear(*inputs)
                self.assertEqual(y.dtype, torch.float16)
                grads = torch.autograd.grad(y, inputs, dy.half().cuda())
                for g in grads:
                    self.assertEqual(g.dtype, dtype)
                for actual, ref in zip((y, *grads), expected, strict=True):
                    torch.testing.assert_close(actual.float().cpu(), ref, rtol=0, atol=0)

    def test_direct_matches_copy(self):
        # Non-square tiles and strided operands exercise both layout loaders.
        rng = torch.Generator().manual_seed(794)
        x, w, dy = [torch.randn(shape, generator=rng).half().cuda().T
                    for shape in [(128, 192), (128, 320), (320, 192)]]
        for need_x, need_w in [(True, True), (True, False), (False, True)]:
            with self.subTest(need_x=need_x, need_w=need_w):
                x.requires_grad_(need_x)
                w.requires_grad_(need_w)
                leaves = tuple(t for t in (x, w) if t.requires_grad)
                grads = []
                for impl in ("copy", "direct"):
                    y = fp16_linear(x, w, backward_impl=impl)
                    grads.append(torch.autograd.grad(y, leaves, dy))
                torch.testing.assert_close(grads[1], grads[0], rtol=0, atol=0)

    def test_no_bias_and_expanded_gradient(self):
        x = torch.ones((64, 128), device="cuda", dtype=torch.float16)
        w = torch.zeros((64, 128), device="cuda", dtype=torch.float16, requires_grad=True)
        fp16_linear(x, w).sum().backward()
        self.assertTrue(torch.equal(w.grad, torch.full_like(w, 64)))

    def test_reject_unsupported_inputs(self):
        x = torch.ones((64, 64), device="cuda", dtype=torch.float16)
        for t in (x.float(), x[:32], x[:, :-1], x.cpu(), x.bfloat16()):
            with self.assertRaises(ValueError):
                fp16_linear(t, x)
        with self.assertRaises(ValueError):
            fp16_linear(x, x, x[0, :-1])
        with self.assertRaises(ValueError):
            fp16_linear(x, x, backward_impl="missing")
