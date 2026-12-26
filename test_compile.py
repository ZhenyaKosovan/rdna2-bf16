"""Tests for rdna2_ops custom_op registration, binding isolation, and torch.compile."""

import tempfile
import unittest
from unittest.mock import patch

import torch

import rdna2
import rdna2_ops
from rdna2 import BF16Linear, DispatchLinear, bf16_linear
from sweep_bf16 import CANDIDATES, build


class BF16CompileAndOpsTests(unittest.TestCase):
    def test_opcheck_forward_and_backward(self):
        binding = rdna2._BINDING_IDS["linear.so"]
        x = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        w = torch.randn((128, 64), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        b = torch.randn((128,), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        dy = torch.randn((64, 128), dtype=torch.bfloat16, device="cuda")
        torch.library.opcheck(
            rdna2_ops.bf16_forward_op,
            (x, w, b, binding, "direct"),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
        )
        torch.library.opcheck(
            rdna2_ops.bf16_backward_op,
            (x.detach(), w.detach(), dy, True, True, binding, "direct"),
            test_utils=("test_schema", "test_faketensor"),
        )

    def test_direct_custom_op_validation_and_binding_immutability(self):
        from pathlib import Path
        binding = rdna2._BINDING_IDS["linear.so"]
        x = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((128, 64), dtype=torch.bfloat16, device="cuda")
        dy = torch.randn((64, 128), dtype=torch.bfloat16, device="cuda")

        # Direct custom_op calls must validate operands BEFORE touching _load
        load_hits = []
        with patch.object(rdna2, "_load", side_effect=lambda *a, **kw: load_hits.append(a)):
            # Invalid dtype
            with self.assertRaises(ValueError):
                rdna2_ops.bf16_forward_op(x.float(), w, None, binding, "direct")
            # Invalid shape / unaligned dims
            with self.assertRaises(ValueError):
                rdna2_ops.bf16_forward_op(x[:32], w, None, binding, "direct")
            # Invalid bias shape
            with self.assertRaises(ValueError):
                rdna2_ops.bf16_forward_op(x, w, torch.zeros(64, dtype=torch.bfloat16, device="cuda"), binding, "direct")
            # Invalid backward_impl caught at forward time
            with self.assertRaises(ValueError):
                rdna2_ops.bf16_forward_op(x, w, None, binding, "bogus")
            # Invalid dY shape in backward
            with self.assertRaises(ValueError):
                rdna2_ops.bf16_backward_op(x, w, dy[:, :64], True, True, binding, "direct")
            # Misaligned contiguous buffer rejected BEFORE _load
            shifted = torch.zeros(4097, dtype=torch.bfloat16, device="cuda")[1:].view(64, 64)
            with self.assertRaises(ValueError):
                rdna2_ops.bf16_forward_op(shifted, w, None, binding, "direct")
            # Device mismatch rejected (simulated current_device != x.device.index)
            with patch.object(torch.cuda, "current_device", return_value=99):
                with self.assertRaises(ValueError):
                    rdna2_ops.bf16_forward_op(x, w, None, binding, "direct")
        self.assertEqual(load_hits, [])

        # PyTorch's Neg dispatch key materializes lazy negation safely before entering the op
        y_pos = rdna2_ops.bf16_forward_op(x, w, None, binding, "direct")
        y_neg = rdna2_ops.bf16_forward_op(torch._neg_view(x), w, None, binding, "direct")
        self.assertTrue(torch.equal(y_neg, -y_pos))

        # Duplicate binding registration with a different loader must raise ValueError
        fake_path = Path("/tmp/rdna2_dup_binding_test_nonexistent.so")
        bid = rdna2_ops.register_binding(fake_path, lambda d, s: None)
        try:
            with self.assertRaises(ValueError):
                rdna2_ops.register_binding(fake_path, lambda d, s: "other")
        finally:
            rdna2_ops.unregister_binding(bid)

    def test_first_order_only_rejects_second_order(self):
        x = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        w = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        y = bf16_linear(x, w)
        with self.assertRaises(RuntimeError):
            gx, = torch.autograd.grad(y.sum(), (x,), create_graph=True)
            gx.sum().backward()

    def test_aot_eager_fullgraph_2d_3d_autocast_and_grad_subsets(self):
        torch._dynamo.reset()
        # 2D and 3D BF16Linear under autocast (FP32 master params) match eager exactly
        for shape in ((64, 64), (2, 32, 64)):
            for use_bias in (True, False):
                with self.subTest(shape=shape, bias=use_bias):
                    torch.manual_seed(1769)
                    m_eager = BF16Linear(64, 128, bias=use_bias, kernel="reg8x8", device="cuda")
                    m_comp = BF16Linear(64, 128, bias=use_bias, kernel="reg8x8", device="cuda")
                    m_comp.load_state_dict(m_eager.state_dict(), strict=True)
                    compiled = torch.compile(m_comp, backend="aot_eager", fullgraph=True)

                    x_e = torch.randn(shape, device="cuda", requires_grad=True)
                    x_c = x_e.detach().clone().requires_grad_()
                    dy = torch.randn((*shape[:-1], 128), dtype=torch.bfloat16, device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y_e = m_eager(x_e)
                        y_c = compiled(x_c)
                    g_e = torch.autograd.grad(y_e, (x_e, *m_eager.parameters()), dy)
                    g_c = torch.autograd.grad(y_c, (x_c, *m_comp.parameters()), dy)
                    self.assertTrue(torch.equal(y_e, y_c))
                    for ge, gc in zip(g_e, g_c, strict=True):
                        self.assertEqual(gc.dtype, torch.float32)
                        self.assertTrue(torch.equal(ge, gc))

        # Requested-gradient subsets: dX-only, dW-only, and bias-only (zero backward HIP calls!)
        x_base = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda")
        w_base = torch.randn((128, 64), dtype=torch.bfloat16, device="cuda")
        b_base = torch.randn((128,), dtype=torch.bfloat16, device="cuda")
        dy = torch.randn((64, 128), dtype=torch.bfloat16, device="cuda")
        fn = torch.compile(lambda a, w, b: bf16_linear(a, w, b, kernel="reg8x8"),
                           backend="aot_eager", fullgraph=True)
        for need_x, need_w, need_b in ((True, False, False), (False, True, False), (False, False, True)):
            with self.subTest(need=(need_x, need_w, need_b)):
                bwd_calls = []
                orig_load = rdna2._load

                def spy(device, symbol="bf16_linear", library_name="linear.so"):
                    if symbol == "bf16_backward":
                        bwd_calls.append(library_name)
                    return orig_load(device, symbol, library_name)

                with patch.object(rdna2, "_load", side_effect=spy):
                    xa = x_base.clone().requires_grad_(need_x)
                    wa = w_base.clone().requires_grad_(need_w)
                    ba = b_base.clone().requires_grad_(need_b)
                    y = fn(xa, wa, ba)
                    leaves = tuple(t for t in (xa, wa, ba) if t.requires_grad)
                    grads = torch.autograd.grad(y, leaves, dy)
                for g in grads:
                    self.assertTrue(torch.isfinite(g).all().item())
                if not need_x and not need_w:
                    self.assertEqual(bwd_calls, [])
                else:
                    self.assertEqual(bwd_calls, ["linear_reg8x8.so"])

    def test_aot_eager_dispatch_linear_no_recompilation_and_noncontig_stream(self):
        torch._dynamo.reset()
        layer = DispatchLinear(64, 128, bias=False, policy="auto", kernel="reg8x8", device="cuda")
        compile_count = 0

        def counting_backend(gm, example_inputs):
            nonlocal compile_count
            compile_count += 1
            return torch._dynamo.backends.debugging.aot_eager(gm, example_inputs)

        compiled = torch.compile(layer, backend=counting_backend, fullgraph=True)
        loaded = []
        orig_load = rdna2._load

        def spy(device, symbol="bf16_linear", library_name="linear.so"):
            loaded.append((symbol, library_name))
            return orig_load(device, symbol, library_name)

        # Supported shape: repeated calls must NOT trigger recompilation, must invoke linear_reg8x8.so
        stream = torch.cuda.Stream()
        with patch.object(rdna2, "_load", side_effect=spy):
            for _ in range(4):
                x_t = torch.randn((32, 2, 64), device="cuda", requires_grad=True)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16):
                    y = compiled(x_t.transpose(0, 1))
                    loss = y.float().square().mean()
                loss.backward()
        torch.cuda.synchronize()
        self.assertEqual(compile_count, 1)
        self.assertIn(("bf16_train_forward", "linear_reg8x8.so"), loaded)
        self.assertIn(("bf16_backward", "linear_reg8x8.so"), loaded)
        # Counters stay untouched during compiled calls
        self.assertEqual(layer.adapter_calls, 0)

        # Unsupported shape (M=60) falls back to stock under fullgraph=True without calling HIP
        loaded.clear()
        with patch.object(rdna2, "_load", side_effect=spy):
            x_bad = torch.randn((60, 64), device="cuda", requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_bad = compiled(x_bad)
                y_bad.float().square().mean().backward()
        self.assertEqual(y_bad.shape, (60, 128))
        self.assertEqual(loaded, [])

        # Opt-in tail_mode="pad" compiles fullgraph=True on irregular M=70, invokes linear_reg8x8.so,
        # and matches eager output and gradients exactly.
        pad_eager = DispatchLinear(
            64, 128, bias=True, policy="auto", kernel="reg8x8", tail_mode="pad", device="cuda"
        )
        pad_comp = DispatchLinear(
            64, 128, bias=True, policy="auto", kernel="reg8x8", tail_mode="pad", device="cuda"
        )
        pad_comp.load_state_dict(pad_eager.state_dict(), strict=True)
        compiled_pad = torch.compile(pad_comp, backend="aot_eager", fullgraph=True)
        loaded.clear()
        x_e = torch.randn((2, 35, 64), device="cuda", requires_grad=True)
        x_c = x_e.detach().clone().requires_grad_()
        dy_p = torch.randn((2, 35, 128), dtype=torch.bfloat16, device="cuda")
        with patch.object(rdna2, "_load", side_effect=spy):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_e = pad_eager(x_e)
                y_c = compiled_pad(x_c)
            g_e = torch.autograd.grad(y_e, (x_e, *pad_eager.parameters()), dy_p)
            g_c = torch.autograd.grad(y_c, (x_c, *pad_comp.parameters()), dy_p)
        self.assertEqual(y_c.shape, (2, 35, 128))
        self.assertTrue(torch.equal(y_e, y_c))
        for a, b in zip(g_e, g_c, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertIn(("bf16_train_forward", "linear_reg8x8.so"), loaded)
        self.assertIn(("bf16_backward", "linear_reg8x8.so"), loaded)

        # Opt-in tail_mode="pad_all" compiles fullgraph=True on unaligned M, N, and K
        # (both aot_eager and inductor) and matches eager outputs & gradients.
        for backend in ("aot_eager", "inductor"):
            with self.subTest(pad_all_backend=backend):
                pa_eager = DispatchLinear(
                    100, 130, bias=True, policy="auto", kernel="reg8x8",
                    tail_mode="pad_all", device="cuda",
                )
                pa_comp = DispatchLinear(
                    100, 130, bias=True, policy="auto", kernel="reg8x8",
                    tail_mode="pad_all", device="cuda",
                )
                pa_comp.load_state_dict(pa_eager.state_dict(), strict=True)
                compiled_pa = torch.compile(pa_comp, backend=backend, fullgraph=True)
                loaded.clear()
                x_e = torch.randn((2, 35, 100), device="cuda", requires_grad=True)
                x_c = x_e.detach().clone().requires_grad_()
                dy_pa = torch.randn((2, 35, 130), dtype=torch.bfloat16, device="cuda")
                with patch.object(rdna2, "_load", side_effect=spy):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y_e = pa_eager(x_e)
                        y_c = compiled_pa(x_c)
                    g_e = torch.autograd.grad(y_e, (x_e, *pa_eager.parameters()), dy_pa)
                    g_c = torch.autograd.grad(y_c, (x_c, *pa_comp.parameters()), dy_pa)
                self.assertEqual(y_c.shape, (2, 35, 130))
                self.assertTrue(torch.equal(y_e, y_c))
                # Forward, dX, and dW come directly from our HIP kernel -> exact equality.
                self.assertTrue(torch.equal(g_e[0], g_c[0]))
                self.assertTrue(torch.equal(g_e[1], g_c[1]))
                if backend == "aot_eager":
                    self.assertTrue(torch.equal(g_e[2], g_c[2]))
                else:
                    # Inductor may fuse the FP32 bias sum reduction with a different tree order;
                    # 1 BF16 ULP is 2^-7 = 0.0078125.
                    rel_db = ((g_e[2].float() - g_c[2].float()).norm()
                              / g_e[2].float().norm().clamp_min(1e-12)).item()
                    self.assertLess(rel_db, 5e-3)
                self.assertIn(("bf16_train_forward", "linear_reg8x8.so"), loaded)
                self.assertIn(("bf16_backward", "linear_reg8x8.so"), loaded)

        # Compiled misaligned contiguous BF16 input raises authoritatively inside custom_op
        bf_layer = DispatchLinear(64, 128, bias=False, policy="auto", kernel="reg8x8", device="cuda").bfloat16()
        comp_bf = torch.compile(bf_layer, backend="aot_eager", fullgraph=True)
        shifted = torch.zeros(4097, dtype=torch.bfloat16, device="cuda")[1:].view(64, 64)
        with self.assertRaises(ValueError):
            comp_bf(shifted)

        # Verify m128 opt-in kernel compiles fullgraph=True and demonstrably loads linear_m128.so
        m128_layer = DispatchLinear(128, 896, bias=True, policy="auto", kernel="m128", device="cuda")
        compiled_m128 = torch.compile(m128_layer, backend="aot_eager", fullgraph=True)
        loaded.clear()
        x_m = torch.randn((128, 128), device="cuda", requires_grad=True)
        with patch.object(rdna2, "_load", side_effect=spy):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_m = compiled_m128(x_m)
            y_m.float().square().mean().backward()
        self.assertEqual(y_m.shape, (128, 896))
        self.assertIn(("bf16_train_forward", "linear_m128.so"), loaded)
        self.assertIn(("bf16_backward", "linear_m128.so"), loaded)

    def test_isolated_candidate_binding_does_not_clobber_control(self):
        # Loading an isolated candidate copy of rdna2.py must register its own distinct
        # binding_id in canonical rdna2_ops without overwriting root control/reg8x8.
        with tempfile.TemporaryDirectory() as tmp:
            cand_mod, cand_lib = build(tmp, CANDIDATES["reg8"], module_name="rdna2_iso_test")
            root_ctrl_id = rdna2._BINDING_IDS["linear.so"]
            root_opt_id = rdna2._BINDING_IDS["linear_reg8x8.so"]
            cand_id = cand_mod._BINDING_IDS["linear.so"]
            self.assertEqual(len({root_ctrl_id, root_opt_id, cand_id}), 3)
            self.assertEqual(cand_id, str(cand_lib.resolve()))

            seen_root, seen_cand = [], []
            orig_root = rdna2._load
            orig_cand = cand_mod._load

            def spy_root(dev, sym="bf16_linear", lib="linear.so"):
                seen_root.append((sym, lib))
                return orig_root(dev, sym, lib)

            def spy_cand(dev, sym="bf16_linear", lib="linear.so"):
                seen_cand.append((sym, lib))
                return orig_cand(dev, sym, lib)

            x = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda")
            w = torch.randn((128, 64), dtype=torch.bfloat16, device="cuda")
            dy = torch.randn((64, 128), dtype=torch.bfloat16, device="cuda")
            with patch.object(rdna2, "_load", side_effect=spy_root), \
                 patch.object(cand_mod, "_load", side_effect=spy_cand):
                xr, wr = x.clone().requires_grad_(), w.clone().requires_grad_()
                yr = rdna2.bf16_linear(xr, wr, kernel="control")
                gr = torch.autograd.grad(yr, (xr, wr), dy)

                xc, wc = x.clone().requires_grad_(), w.clone().requires_grad_()
                yc = cand_mod.bf16_linear(xc, wc, kernel="control")
                gc = torch.autograd.grad(yc, (xc, wc), dy)

            self.assertEqual(seen_root, [("bf16_train_forward", "linear.so"), ("bf16_backward", "linear.so")])
            self.assertEqual(seen_cand, [("bf16_train_forward", "linear.so"), ("bf16_backward", "linear.so")])
            self.assertTrue(torch.equal(yr, yc))
            for a, b in zip(gr, gc, strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_inductor_fullgraph_training_smoke(self):
        torch._dynamo.reset()
        torch.manual_seed(1769)
        eager = torch.nn.Sequential(
            DispatchLinear(64, 128, bias=False, policy="auto", kernel="reg8x8", device="cuda"),
            torch.nn.SiLU(),
            DispatchLinear(128, 64, bias=False, policy="auto", kernel="reg8x8", device="cuda"),
        )
        comp_mod = torch.nn.Sequential(
            DispatchLinear(64, 128, bias=False, policy="auto", kernel="reg8x8", device="cuda"),
            torch.nn.SiLU(),
            DispatchLinear(128, 64, bias=False, policy="auto", kernel="reg8x8", device="cuda"),
        )
        comp_mod.load_state_dict(eager.state_dict(), strict=True)
        compiled = torch.compile(comp_mod, backend="inductor", fullgraph=True)

        opt_e = torch.optim.AdamW(eager.parameters(), lr=1e-3)
        opt_c = torch.optim.AdamW(comp_mod.parameters(), lr=1e-3)
        x = torch.randn((2, 32, 64), device="cuda")

        for _ in range(3):
            opt_e.zero_grad(set_to_none=True)
            opt_c.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ye = eager(x)
                le = ye.float().square().mean()
                yc = compiled(x)
                lc = yc.float().square().mean()
            le.backward()
            lc.backward()
            opt_e.step()
            opt_c.step()

        torch.testing.assert_close(yc.float(), ye.float(), rtol=1e-2, atol=1e-2)
        for (_, pe), (_, pc) in zip(eager.named_parameters(), comp_mod.named_parameters(), strict=True):
            self.assertTrue(torch.isfinite(pc).all().item())
            self.assertTrue(torch.isfinite(pc.grad).all().item())
            torch.testing.assert_close(pc, pe, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
