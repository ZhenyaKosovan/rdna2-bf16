"""Checks for tiled BF16 training. Run ./autoresearch.sh test."""

import unittest

import torch

from rdna2 import (BF16Linear, DispatchLinear, bf16_linear, dispatch_summary,
                   replace_linear, reset_dispatch_stats)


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

        # Misaligned contiguous BF16 buffer, 1D/unaligned-3D, FP32 without autocast, lazy negation, CPU
        layer_bf = DispatchLinear(64, 128, bias=False, policy="auto", device="cuda").bfloat16()
        shifted = x_ok.new_zeros(4097)[1:].view(64, 64)
        layer_bf(shifted)
        self.assertEqual(layer_bf.fallback_counts["misaligned_buffer"], 1)
        # Aligned 3D [2, 32, 64] (M_flat = 64) now succeeds via adapter!
        y_3d = layer_bf(x_ok.view(2, 32, 64))
        self.assertEqual(y_3d.shape, (2, 32, 128))
        self.assertEqual(layer_bf.adapter_calls, 1)
        # 1D input falls back as unsupported_shape
        layer_bf(x_ok[0])
        self.assertEqual(layer_bf.fallback_counts["unsupported_shape"], 1)
        # Unaligned 3D [2, 30, 64] (M_flat = 60) falls back as unaligned_tile_dim
        layer_bf(torch.randn((2, 30, 64), dtype=torch.bfloat16, device="cuda"))
        self.assertEqual(layer_bf.fallback_counts["unaligned_tile_dim"], 1)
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

        # Verify default public APIs route through linear_reg8x8.so while explicit
        # kernel="control" routes through linear.so, with exact tensor equality.
        self.assertEqual(rdna2.DEFAULT_BF16_KERNEL, "reg8x8")
        from unittest.mock import patch
        b = torch.randn((192,), dtype=torch.bfloat16, device="cuda")
        dy = torch.randn((128, 192), dtype=torch.bfloat16, device="cuda")
        outs = {}
        loaded_default, loaded_control = [], []
        orig_load = rdna2._load

        def make_spy(bucket):
            def spy_load(device, symbol="bf16_linear", library_name="linear.so"):
                bucket.append((symbol, library_name))
                return orig_load(device, symbol, library_name)
            return spy_load

        # Default bf16_linear() -> linear_reg8x8.so
        with patch.object(rdna2, "_load", side_effect=make_spy(loaded_default)):
            xc = x.detach().clone().requires_grad_()
            wc = w.detach().clone().requires_grad_()
            bc = b.detach().clone().requires_grad_()
            y = bf16_linear(xc, wc, bc)
            grads = torch.autograd.grad(y, (xc, wc, bc), dy)
            outs["reg8x8"] = (y, *grads)
        self.assertEqual(loaded_default, [
            ("bf16_train_forward", "linear_reg8x8.so"),
            ("bf16_backward", "linear_reg8x8.so"),
        ])

        # Explicit kernel="control" -> linear.so
        with patch.object(rdna2, "_load", side_effect=make_spy(loaded_control)):
            xc = x.detach().clone().requires_grad_()
            wc = w.detach().clone().requires_grad_()
            bc = b.detach().clone().requires_grad_()
            y = bf16_linear(xc, wc, bc, kernel="control")
            grads = torch.autograd.grad(y, (xc, wc, bc), dy)
            outs["control"] = (y, *grads)
        self.assertEqual(loaded_control, [
            ("bf16_train_forward", "linear.so"),
            ("bf16_backward", "linear.so"),
        ])
        for t_ctrl, t_opt in zip(outs["control"], outs["reg8x8"], strict=True):
            self.assertTrue(torch.equal(t_ctrl, t_opt))

        # Verify opt-in kernel="m128" routes through linear_m128.so, passes both 128x64 primary
        # and 64x64 fallback ISA resource checks, and matches reg8x8 bit-for-bit.
        m128_lib = Path(rdna2.__file__).with_name("linear_m128.so")
        if m128_lib.exists():
            m128_isa = profile_report.isa(m128_lib, expected_config=(128, 8, 8, 4, False, True, False, 64, True))
            profile_report.validate_isa_resources(m128_isa, (128, 8, 8, 4, False, True, False, 64, True))
            loaded_m128 = []
            with patch.object(rdna2, "_load", side_effect=make_spy(loaded_m128)):
                x_m = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                w_m = torch.randn((896, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                b_m = torch.randn((896,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                dy_m = torch.randn((128, 896), device="cuda", dtype=torch.bfloat16)
                y_m = bf16_linear(x_m, w_m, b_m, kernel="m128")
                g_m = torch.autograd.grad(y_m, (x_m, w_m, b_m), dy_m)
            self.assertEqual(loaded_m128, [
                ("bf16_train_forward", "linear_m128.so"),
                ("bf16_backward", "linear_m128.so"),
            ])
            y_r = bf16_linear(x_m, w_m, b_m, kernel="reg8x8")
            g_r = torch.autograd.grad(y_r, (x_m, w_m, b_m), dy_m)
            self.assertTrue(torch.equal(y_m.view(torch.uint16), y_r.view(torch.uint16)))
            for gm, gr in zip(g_m, g_r, strict=True):
                self.assertTrue(torch.equal(gm.view(torch.uint16), gr.view(torch.uint16)))

        # Default BF16Linear() and DispatchLinear() also default to reg8x8
        m_ctrl = BF16Linear(64, 192, device="cuda", kernel="control")
        m_opt = DispatchLinear(64, 192, device="cuda", policy="auto")
        self.assertEqual(m_opt.kernel, "reg8x8")
        self.assertEqual(BF16Linear(64, 192).kernel, "reg8x8")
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

    def test_nd_activations_and_leaf_gradients(self):
        rng = torch.Generator().manual_seed(1769)
        w_base = torch.randn((128, 64), generator=rng).cuda()
        b_base = torch.randn((128,), generator=rng).cuda()

        # 1) Contiguous 3D [2, 32, 64] and 4D [2, 4, 8, 64] match explicit 2D flattening exactly
        for shape in ((2, 32, 64), (2, 4, 8, 64)):
            with self.subTest(shape=shape):
                x_base = torch.randn(shape, generator=rng).cuda()
                dy = torch.randn((*shape[:-1], 128), generator=rng).bfloat16().cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x_nd = x_base.clone().requires_grad_()
                    w_nd = w_base.clone().requires_grad_()
                    b_nd = b_base.clone().requires_grad_()
                    y_nd = bf16_linear(x_nd, w_nd, b_nd)
                    g_nd = torch.autograd.grad(y_nd, (x_nd, w_nd, b_nd), dy)

                    x_2d = x_base.reshape(-1, 64).clone().requires_grad_()
                    w_2d = w_base.clone().requires_grad_()
                    b_2d = b_base.clone().requires_grad_()
                    y_2d = bf16_linear(x_2d, w_2d, b_2d)
                    g_2d = torch.autograd.grad(y_2d, (x_2d, w_2d, b_2d), dy.reshape(-1, 128))

                self.assertEqual(y_nd.shape, (*shape[:-1], 128))
                self.assertTrue(torch.equal(y_nd, y_2d.reshape(*shape[:-1], 128)))
                self.assertTrue(torch.equal(g_nd[0], g_2d[0].reshape(shape)))
                self.assertTrue(torch.equal(g_nd[1], g_2d[1]))
                self.assertTrue(torch.equal(g_nd[2], g_2d[2]))

        # 2) Non-contiguous transposed 3D view & expanded zero-stride input: check leaf gradients
        leaf = torch.randn((32, 2, 64), generator=rng).cuda().requires_grad_()
        w = w_base.clone().requires_grad_()
        dy = torch.randn((2, 32, 128), generator=rng).bfloat16().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_t = bf16_linear(leaf.transpose(0, 1), w)
        g_leaf, g_w = torch.autograd.grad(y_t, (leaf, w), dy)
        leaf_ref = leaf.detach().clone().requires_grad_()
        w_ref = w.detach().clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_ref = bf16_linear(leaf_ref.transpose(0, 1).contiguous().reshape(64, 64), w_ref).reshape(2, 32, 128)
        g_leaf_ref, g_w_ref = torch.autograd.grad(y_ref, (leaf_ref, w_ref), dy)
        self.assertTrue(torch.equal(g_leaf, g_leaf_ref))
        self.assertTrue(torch.equal(g_w, g_w_ref))

        # Expanded zero-stride input: [1, 1, 64].expand(2, 32, 64)
        base_row = torch.randn((1, 1, 64), generator=rng).cuda().requires_grad_()
        w_exp = w_base.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_exp = bf16_linear(base_row.expand(2, 32, 64), w_exp)
        g_row, = torch.autograd.grad(y_exp, (base_row,), dy)
        self.assertEqual(g_row.shape, (1, 1, 64))
        self.assertTrue(torch.isfinite(g_row).all().item())

        # 3) 1D, 0D, and empty dims rejected strictly
        w_bf = w_base.bfloat16()
        for bad in (
            torch.randn((64,), dtype=torch.bfloat16, device="cuda"),
            torch.tensor(1.0, dtype=torch.bfloat16, device="cuda"),
            torch.empty((0, 64, 64), dtype=torch.bfloat16, device="cuda"),
        ):
            with self.assertRaises(ValueError):
                bf16_linear(bad, w_bf)

    def test_replace_linear_and_dispatch_summary(self):
        class CustomLinearSub(torch.nn.Linear):
            pass

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(128, 64)
                self.proj = torch.nn.Linear(64, 128, bias=False)
                self.shared = torch.nn.Linear(128, 64)
                self.shared_alias = self.shared
                self.custom = CustomLinearSub(64, 64)
                self.lm_head = torch.nn.Linear(64, 128, bias=False)
                # Tied weight with embedding
                self.lm_head.weight = self.embed.weight
                self.unused = torch.nn.Linear(64, 64)

        m = TinyModel().cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        hook_hits = []
        m.proj.register_forward_hook(lambda _mod, _inp, _out: hook_hits.append(1))
        orig_proj = m.proj
        orig_proj_w = m.proj.weight
        orig_lm_w = m.lm_head.weight
        m.eval()

        # Skip one alias of shared -> shared instance skipped everywhere; lm_head converted & stays tied
        ret = replace_linear(m, kernel="control", policy="auto", skip_names=("shared_alias",))
        self.assertIs(ret, m)
        self.assertIs(m.proj, orig_proj)
        self.assertIsInstance(m.proj, DispatchLinear)
        self.assertIs(m.proj.weight, orig_proj_w)
        self.assertIs(m.lm_head.weight, m.embed.weight)
        self.assertIs(m.lm_head.weight, orig_lm_w)
        self.assertIs(type(m.custom), CustomLinearSub)
        self.assertIs(type(m.shared), torch.nn.Linear)
        self.assertIs(type(m.shared_alias), torch.nn.Linear)
        self.assertFalse(m.proj.training)

        # Idempotent second call
        replace_linear(m, kernel="control", policy="auto", skip_names=("shared_alias",))
        self.assertIs(m.proj, orig_proj)

        # Forward + backward updates original optimizer parameter reference and fires existing hook
        x = torch.randn((2, 32, 64), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = m.proj(x)
            out = m.lm_head(m.shared(h))
            loss = out.float().square().mean()
        loss.backward()
        opt.step()
        self.assertEqual(len(hook_hits), 1)
        self.assertGreater(opt.state[orig_proj_w]["step"].item(), 0)

        # Summary reports calls, uncalled module, and JSON-serializability
        import json
        summary = dispatch_summary(m)
        json.dumps(summary)
        self.assertEqual(summary["adapter_calls"], 2)
        self.assertEqual(summary["fallback_calls"], 0)
        self.assertIn("unused", summary["uncalled_modules"])

        # Reset stats
        reset_dispatch_stats(m)
        self.assertEqual(dispatch_summary(m)["adapter_calls"], 0)

        # Root bare nn.Linear conversion
        bare = torch.nn.Linear(64, 64).cuda()
        bare_w = bare.weight
        replace_linear(bare, kernel="control")
        self.assertIsInstance(bare, DispatchLinear)
        self.assertIs(bare.weight, bare_w)

        # Bare string skip_names rejected
        with self.assertRaises(TypeError):
            replace_linear(m, kernel="control", skip_names="lm_head")

        # Conflicting attributes/submodules on plain nn.Linear are skipped without mutation
        m_attr = torch.nn.Linear(64, 64).cuda()
        m_attr.kernel = "custom_meta"
        replace_linear(m_attr, kernel="control")
        self.assertIs(type(m_attr), torch.nn.Linear)
        self.assertEqual(m_attr.kernel, "custom_meta")

        m_child = torch.nn.Linear(64, 64).cuda()
        m_child.adapter = torch.nn.Identity()
        replace_linear(m_child, kernel="control")
        self.assertIs(type(m_child), torch.nn.Linear)
        self.assertIsInstance(m_child.adapter, torch.nn.Identity)

        # Converted shared aliases are counted once and report their aliases list
        class SharedConverted(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 64, bias=False)
                self.b = self.a

        sc = SharedConverted().cuda()
        replace_linear(sc, kernel="control")
        self.assertIs(sc.a, sc.b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sc.a(torch.randn((64, 64), device="cuda"))
            sc.b(torch.randn((64, 64), device="cuda"))
        sc_sum = dispatch_summary(sc)
        self.assertEqual(sc_sum["adapter_calls"], 2)
        self.assertEqual(sc_sum["by_module"]["a"]["aliases"], ["a", "b"])

    def test_tail_mode_pad_2d_3d_bias_and_fallback(self):
        rng = torch.Generator().manual_seed(1769)
        for shape in ((70, 64), (2, 35, 64)):
            for use_bias in (False, True):
                with self.subTest(shape=shape, bias=use_bias):
                    stock = torch.nn.Linear(64, 128, bias=use_bias, device="cuda")
                    padded = DispatchLinear(
                        64, 128, bias=use_bias, policy="auto", kernel="control",
                        tail_mode="pad", device="cuda",
                    )
                    padded.load_state_dict(stock.state_dict(), strict=True)
                    x_s = torch.randn(shape, generator=rng).cuda().requires_grad_()
                    x_p = x_s.detach().clone().requires_grad_()
                    dy = torch.randn((*shape[:-1], 128), generator=rng).bfloat16().cuda()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y_s = stock(x_s)
                        y_p = padded(x_p)
                    g_s = torch.autograd.grad(y_s, (x_s, *stock.parameters()), dy)
                    g_p = torch.autograd.grad(y_p, (x_p, *padded.parameters()), dy)
                    self.assertEqual(y_p.shape, y_s.shape)
                    self.assertEqual(padded.adapter_calls, 1)
                    self.assertEqual(padded.padded_calls, 1)
                    self.assertEqual(padded.padded_rows, 58)  # 70 -> 128
                    self.assertEqual(padded.stock_calls, 0)
                    for ref, act in zip((y_s, *g_s), (y_p, *g_p), strict=True):
                        rel = ((act.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
                        self.assertLess(rel, 0.01)

        # Aligned M does zero padding even when tail_mode="pad"
        aligned = DispatchLinear(64, 128, bias=False, policy="auto", tail_mode="pad", device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            aligned(torch.randn((64, 64), device="cuda"))
        self.assertEqual(aligned.adapter_calls, 1)
        self.assertEqual(aligned.padded_calls, 0)
        self.assertEqual(aligned.padded_rows, 0)

        # Unaligned N and unaligned K still fall back to stock cleanly
        bad_n = DispatchLinear(64, 100, bias=False, policy="auto", tail_mode="pad", device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bad_n(torch.randn((70, 64), device="cuda"))
        self.assertEqual(bad_n.adapter_calls, 0)
        self.assertEqual(bad_n.padded_calls, 0)
        self.assertEqual(bad_n.fallback_counts["unaligned_tile_dim"], 1)

        bad_k = DispatchLinear(100, 64, bias=False, policy="auto", tail_mode="pad", device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bad_k(torch.randn((70, 100), device="cuda"))
        self.assertEqual(bad_k.adapter_calls, 0)
        self.assertEqual(bad_k.fallback_counts["unaligned_tile_dim"], 1)

        # Edge irregular M values: M=1, M=63, M=65
        for m_edge, exp_pad in ((1, 63), (63, 1), (65, 63)):
            with self.subTest(m_edge=m_edge):
                stock_e = torch.nn.Linear(64, 64, bias=True, device="cuda")
                pad_e = DispatchLinear(64, 64, bias=True, policy="auto", kernel="control",
                                       tail_mode="pad", device="cuda")
                pad_e.load_state_dict(stock_e.state_dict(), strict=True)
                xs = torch.randn((m_edge, 64), device="cuda", requires_grad=True)
                xp = xs.detach().clone().requires_grad_()
                dy = torch.randn((m_edge, 64), dtype=torch.bfloat16, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ys = stock_e(xs)
                    yp = pad_e(xp)
                gs = torch.autograd.grad(ys, (xs, *stock_e.parameters()), dy)
                gp = torch.autograd.grad(yp, (xp, *pad_e.parameters()), dy)
                self.assertEqual(pad_e.padded_rows, exp_pad)
                for ref, act in zip((ys, *gs), (yp, *gp), strict=True):
                    rel = ((act.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
                    self.assertLess(rel, 0.01)

        with self.assertRaises(ValueError):
            DispatchLinear(64, 128, tail_mode="invalid")

    def test_tail_mode_pad_all_mnk_2d_3d_bias_and_summary(self):
        rng = torch.Generator().manual_seed(1769)
        cases = (
            ((128, 64), 100, 0, 28, 0),       # unaligned N only
            ((128, 100), 64, 0, 0, 28),       # unaligned K only
            ((128, 100), 130, 0, 62, 28),     # unaligned N and K
            ((70, 100), 130, 58, 62, 28),     # all three unaligned (2D)
            ((2, 35, 100), 130, 58, 62, 28),  # all three unaligned (3D)
            ((1, 1), 1, 63, 63, 63),          # minimum edge dims
        )
        for shape, n_out, exp_pm, exp_pn, exp_pk in cases:
            k_in = shape[-1]
            for use_bias in (False, True):
                with self.subTest(shape=shape, n_out=n_out, bias=use_bias):
                    stock = torch.nn.Linear(k_in, n_out, bias=use_bias, device="cuda")
                    padded = DispatchLinear(
                        k_in, n_out, bias=use_bias, policy="auto",
                        tail_mode="pad_all", device="cuda",
                    )
                    padded.load_state_dict(stock.state_dict(), strict=True)
                    x_s = torch.randn(shape, generator=rng).cuda().requires_grad_()
                    x_p = x_s.detach().clone().requires_grad_()
                    dy = torch.randn((*shape[:-1], n_out), generator=rng).bfloat16().cuda()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y_s = stock(x_s)
                        y_p = padded(x_p)
                    g_s = torch.autograd.grad(y_s, (x_s, *stock.parameters()), dy)
                    g_p = torch.autograd.grad(y_p, (x_p, *padded.parameters()), dy)
                    self.assertEqual(y_p.shape, y_s.shape)
                    self.assertEqual(padded.adapter_calls, 1)
                    self.assertEqual(padded.padded_calls, 1)
                    self.assertEqual(padded.padded_rows, exp_pm)
                    self.assertEqual(padded.padded_cols, exp_pn)
                    self.assertEqual(padded.padded_k, exp_pk)
                    self.assertEqual(padded.stock_calls, 0)
                    for ref, act in zip((y_s, *g_s), (y_p, *g_p), strict=True):
                        rel = ((act.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
                        self.assertLess(rel, 0.01)

        # Aligned dimensions do zero padding even under tail_mode="pad_all"
        aligned = DispatchLinear(64, 128, bias=False, policy="auto", tail_mode="pad_all", device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            aligned(torch.randn((64, 64), device="cuda"))
        self.assertEqual(aligned.adapter_calls, 1)
        self.assertEqual(aligned.padded_calls, 0)
        self.assertEqual((aligned.padded_rows, aligned.padded_cols, aligned.padded_k), (0, 0, 0))

        # replace_linear(..., tail_mode="pad_all") propagates and aggregates stats in dispatch_summary
        model = torch.nn.Sequential(
            torch.nn.Linear(100, 130, bias=False),
            torch.nn.SiLU(),
            torch.nn.Linear(130, 70, bias=True),
        ).cuda()
        replace_linear(model, policy="auto", tail_mode="pad_all")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(torch.randn((2, 35, 100), device="cuda"))
        self.assertEqual(out.shape, (2, 35, 70))
        summary = dispatch_summary(model)
        self.assertEqual(summary["adapter_calls"], 2)
        self.assertEqual(summary["padded_calls"], 2)
        self.assertEqual(summary["padded_rows"], 58 * 2)
        self.assertEqual(summary["padded_cols"], 62 + 58)
        self.assertEqual(summary["padded_k"], 28 + 62)
        self.assertEqual(summary["fallback_calls"], 0)

    def test_rdna2_build_arch_helpers_and_on_demand_build(self):
        import os
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import rdna2_build
        from profile_report import isa, validate_isa_resources

        self.assertEqual(rdna2_build.normalize_arch("gfx1031:sramecc-:xnack-"), "gfx1031")
        for arch in rdna2_build.SUPPORTED_RDNA2_ARCHES:
            self.assertTrue(rdna2_build.is_rdna2_arch(arch))
        for bad in ("gfx90a", "gfx1100", "sm_80", ""):
            self.assertFalse(rdna2_build.is_rdna2_arch(bad))
            with self.assertRaises(ValueError):
                rdna2_build.validate_arch(bad)

        self.assertEqual(rdna2_build.library_filename("control", "gfx1030"), "linear.so")
        self.assertEqual(rdna2_build.library_filename("reg8x8", "gfx1030"), "linear_reg8x8.so")
        self.assertEqual(rdna2_build.library_filename("control", "gfx1031"), "linear_gfx1031.so")
        self.assertEqual(rdna2_build.library_filename("reg8x8", "gfx1032"), "linear_reg8x8_gfx1032.so")
        self.assertEqual(rdna2_build.kernel_for_library_name("linear_reg8x8_gfx1031.so"), "reg8x8")
        self.assertIsNone(rdna2_build.kernel_for_library_name("does_not_exist.so"))

        # Verify resolve_library_path honors auto_build=False and builds on demand into RDNA2_CACHE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            empty_mod = Path(tmp) / "empty_mod"
            cache_dir = Path(tmp) / "cache"
            empty_mod.mkdir()
            with patch.dict(os.environ, {"RDNA2_CACHE_DIR": str(cache_dir)}):
                with self.assertRaises(FileNotFoundError):
                    rdna2_build.resolve_library_path(
                        "linear_reg8x8.so", arch="gfx1030", module_dir=empty_mod, auto_build=False
                    )
                built = rdna2_build.resolve_library_path(
                    "linear_reg8x8.so", arch="gfx1030", module_dir=empty_mod, auto_build=True
                )
                self.assertEqual(built, cache_dir / "linear_reg8x8.so")
                self.assertTrue(built.is_file())
                info = isa(built, expected_config=(64, 8, 8, 4, False))
                validate_isa_resources(info, (64, 8, 8, 4, False))
