"""Checks for tiled BF16 training. Run ./autoresearch.sh test."""

import unittest

import torch

from rdna2 import BF16Linear, DispatchLinear, bf16_linear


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

    def test_dispatch_linear_policies_and_checkpoint_compatibility(self):
        # Supported shape uses adapter with zero fallback in auto and strict modes
        x_ok = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda")
        x_bad = torch.randn((60, 64), dtype=torch.bfloat16, device="cuda")

        layer_auto = DispatchLinear(64, 128, bias=False, policy="auto", device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_ok = layer_auto(x_ok)
            y_bad = layer_auto(x_bad)
        self.assertEqual(y_ok.dtype, torch.bfloat16)
        self.assertEqual(y_bad.dtype, torch.bfloat16)
        self.assertEqual(layer_auto.adapter_calls, 1)
        self.assertEqual(layer_auto.stock_calls, 1)
        self.assertEqual(dict(layer_auto.fallback_counts), {"unaligned_tile_dim": 1})

        # Strict mode succeeds on supported shape and rejects unsupported shape
        layer_strict = DispatchLinear(64, 128, bias=False, policy="strict", device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_strict = layer_strict(x_ok)
        self.assertEqual(y_strict.dtype, torch.bfloat16)
        self.assertEqual(layer_strict.adapter_calls, 1)
        with self.assertRaises(ValueError):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                layer_strict(x_bad)

        # FP16 autocast falls back in auto mode (and rejects in strict mode) even for BF16 inputs
        with torch.autocast("cuda", dtype=torch.float16):
            y_fp16 = layer_auto(x_ok.float())
            with self.assertRaises(ValueError):
                layer_strict(x_ok)
        self.assertEqual(y_fp16.dtype, torch.float16)
        self.assertEqual(layer_auto.fallback_counts["unsupported_autocast_dtype"], 1)

        # Misaligned contiguous BF16 buffer, rank-3, FP32 without autocast, lazy negation, CPU
        layer_bf = DispatchLinear(64, 128, bias=False, policy="auto", device="cuda").bfloat16()
        shifted = x_ok.new_zeros(4097)[1:].view(64, 64)
        layer_bf(shifted)
        self.assertEqual(layer_bf.fallback_counts["misaligned_buffer"], 1)
        layer_bf(x_ok.view(2, 32, 64))
        self.assertEqual(layer_bf.fallback_counts["unsupported_shape"], 1)
        lazy_neg = torch._neg_view(x_ok)
        self.assertTrue(lazy_neg.is_neg())
        self.assertEqual(layer_bf.unsupported_reason(lazy_neg), "unsupported_layout")
        layer_bf(lazy_neg)
        self.assertEqual(layer_bf.fallback_counts["unsupported_layout"], 1)
        self.assertEqual(layer_auto.unsupported_reason(x_ok.float()), "unsupported_dtype")
        self.assertEqual(layer_auto.unsupported_reason(x_ok.cpu()), "unsupported_device")

        # Stock mode never invokes adapter
        layer_stock = DispatchLinear(64, 128, bias=False, policy="stock", device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            layer_stock(x_ok)
        self.assertEqual(layer_stock.adapter_calls, 0)
        self.assertEqual(layer_stock.stock_calls, 1)

        # HIP / adapter RuntimeErrors must NEVER be caught and silently retried with stock
        def failing_adapter(*args, **kwargs):
            raise RuntimeError("simulated HIP launch failure")

        layer_err = DispatchLinear(64, 128, bias=False, policy="auto", adapter=failing_adapter, device="cuda")
        with self.assertRaises(RuntimeError):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                layer_err(x_ok)
        self.assertEqual(layer_err.adapter_calls, 0)
        self.assertEqual(layer_err.stock_calls, 0)

        # Checkpoint keys match stock nn.Linear strictly
        stock_ref = torch.nn.Linear(64, 128, bias=False, device="cuda")
        stock_ref.load_state_dict(layer_auto.state_dict(), strict=True)
        self.assertTrue(torch.equal(stock_ref.weight, layer_auto.weight))

    def test_reg8x8_public_api_and_rollback(self):
        from pathlib import Path
        import rdna2

        # Unknown kernel name rejected everywhere
        x = torch.randn((128, 64), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((192, 64), dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(ValueError):
            bf16_linear(x, w, kernel="missing")
        with self.assertRaises(ValueError):
            BF16Linear(64, 192, kernel="missing")
        with self.assertRaises(ValueError):
            DispatchLinear(64, 192, kernel="missing")

        # Missing compiled library fails explicitly (never silently falls back)
        with self.assertRaises(FileNotFoundError):
            rdna2._load(0, "bf16_train_forward", "nonexistent_bf16_lib.so")

        reg8x8_lib = Path(rdna2.__file__).with_name("linear_reg8x8.so")
        if not reg8x8_lib.exists():
            self.skipTest("linear_reg8x8.so not built in isolated candidate directory")

        # Verify linear_reg8x8.so actually holds the (64, 8, 8, 4, False) zero-spill kernels
        import profile_report
        isa_info = profile_report.isa(reg8x8_lib, expected_config=(64, 8, 8, 4, False))
        profile_report.validate_isa_resources(isa_info, (64, 8, 8, 4, False))

        # Exact tensor equality between kernel="control" and kernel="reg8x8" across public APIs,
        # plus direct proof that both forward and backward resolve through linear_reg8x8.so.
        from unittest.mock import patch
        b = torch.randn((192,), dtype=torch.bfloat16, device="cuda")
        dy = torch.randn((128, 192), dtype=torch.bfloat16, device="cuda")
        outs = {}
        loaded_libs = []
        orig_load = rdna2._load

        def spy_load(device, symbol="bf16_linear", library_name="linear.so"):
            loaded_libs.append((symbol, library_name))
            return orig_load(device, symbol, library_name)

        with patch.object(rdna2, "_load", side_effect=spy_load):
            for kname in ("control", "reg8x8"):
                xc = x.detach().clone().requires_grad_()
                wc = w.detach().clone().requires_grad_()
                bc = b.detach().clone().requires_grad_()
                y = bf16_linear(xc, wc, bc, kernel=kname)
                grads = torch.autograd.grad(y, (xc, wc, bc), dy)
                outs[kname] = (y, *grads)
        self.assertIn(("bf16_train_forward", "linear_reg8x8.so"), loaded_libs)
        self.assertIn(("bf16_backward", "linear_reg8x8.so"), loaded_libs)
        for t_ctrl, t_opt in zip(outs["control"], outs["reg8x8"], strict=True):
            self.assertTrue(torch.equal(t_ctrl, t_opt))

        # BF16Linear & DispatchLinear with kernel="reg8x8" match control over 5 AdamW updates
        m_ctrl = BF16Linear(64, 192, device="cuda", kernel="control")
        m_opt = DispatchLinear(64, 192, device="cuda", policy="auto", kernel="reg8x8")
        m_opt.load_state_dict(m_ctrl.state_dict(), strict=True)
        opt_c = torch.optim.AdamW(m_ctrl.parameters(), lr=1e-3)
        opt_o = torch.optim.AdamW(m_opt.parameters(), lr=1e-3)
        inp = torch.randn((128, 64), device="cuda")
        for _ in range(5):
            for m, o in ((m_ctrl, opt_c), (m_opt, opt_o)):
                o.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(inp).float().square().mean()
                loss.backward()
                o.step()
        self.assertEqual(m_opt.adapter_calls, 5)
        self.assertEqual(m_opt.stock_calls, 0)
        for (_, pc), (_, po) in zip(m_ctrl.named_parameters(), m_opt.named_parameters(), strict=True):
            self.assertTrue(torch.equal(pc.detach(), po.detach()))
            self.assertTrue(torch.equal(pc.grad, po.grad))
