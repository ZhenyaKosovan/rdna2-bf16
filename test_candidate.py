"""Compile an isolated candidate library, inspect its ISA, and verify exact correctness."""

import argparse
from functools import partial
import json
import sys
import tempfile
import unittest

import torch

import profile_report
import rdna2 as control_mod
from sweep_bf16 import CANDIDATES, EXPECTED_CONFIG, build
from train_bf16 import EPS, LR, SEED, autoencoder, train_step

SHAPES = [
    (64, 64, 64),
    (128, 192, 64),
    (192, 320, 128),
    (320, 192, 256),
    (128, 832, 1024),   # 13 primary forward WGs -> fallback boundary
    (128, 896, 1024),   # 14 primary forward WGs -> exact threshold
    (128, 960, 1024),   # 15 primary forward WGs -> primary
    (192, 1024, 1024),  # non-128 M, large matrix
    (1024, 192, 1024),  # primary fwd/dX, fallback dW
    (1024, 1024, 64),   # primary fwd, fallback dX/dW
    (1024, 2048, 1024),
    (1024, 1024, 2048),
]


def _bitwise_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    a_c, b_c = a.detach().contiguous(), b.detach().contiguous()
    if a_c.dtype == torch.bfloat16:
        return torch.equal(a_c.view(torch.uint16), b_c.view(torch.uint16))
    if a_c.dtype == torch.float32:
        return torch.equal(a_c.view(torch.int32), b_c.view(torch.int32))
    return torch.equal(a_c, b_c)


def verify_exact_vs_control(cand_mod):
    """Compare candidate against control on exact BF16 forward, bias, dX, dW, dB."""
    stream = torch.cuda.Stream()
    rng = torch.Generator().manual_seed(1769)
    checked = 0
    for m, n, k in SHAPES:
        x_base = torch.randn((m, k), generator=rng).bfloat16().cuda()
        w_base = torch.randn((n, k), generator=rng).bfloat16().cuda()
        b_base = torch.randn((n,), generator=rng).bfloat16().cuda()
        dy = torch.randn((m, n), generator=rng).bfloat16().cuda()
        stream.wait_stream(torch.cuda.current_stream())
        grad_combos = [
            (False, True, True), (False, True, False), (False, False, True),
            (True, True, True), (True, True, False), (True, False, True),
            (True, False, False),  # bias-only gradient
        ]
        for use_bias, need_x, need_w in grad_combos:
            with torch.cuda.stream(stream):
                def run_one(mod, impl):
                    x = x_base.detach().clone().requires_grad_(need_x)
                    w = w_base.detach().clone().requires_grad_(need_w)
                    b = b_base.detach().clone().requires_grad_(use_bias) if use_bias else None
                    y = mod.bf16_linear(x, w, b, backward_impl=impl, kernel='control')
                    leaves = tuple(t for t in (x, w, b) if t is not None and t.requires_grad)
                    grads = torch.autograd.grad(y, leaves, dy)
                    return y, grads

                ref_y, ref_g = run_one(control_mod, 'direct')
                cand_y, cand_g = run_one(cand_mod, 'direct')
                cand_copy_y, cand_copy_g = run_one(cand_mod, 'copy')
            torch.cuda.synchronize()
            if not _bitwise_equal(cand_y, ref_y):
                raise AssertionError(f'forward mismatch vs control at {(m, n, k)} bias={use_bias}')
            if not _bitwise_equal(cand_copy_y, cand_y):
                raise AssertionError(f'forward copy vs direct mismatch at {(m, n, k)}')
            for idx, (cg, rg, ccg) in enumerate(zip(cand_g, ref_g, cand_copy_g, strict=True)):
                if not _bitwise_equal(cg, rg):
                    raise AssertionError(
                        f'grad[{idx}] mismatch vs control at {(m, n, k)} bias={use_bias} '
                        f'need={(need_x, need_w)}'
                    )
                if not _bitwise_equal(cg, ccg):
                    raise AssertionError(
                        f'grad[{idx}] direct vs copy mismatch at {(m, n, k)} bias={use_bias} '
                        f'need={(need_x, need_w)}'
                    )
            checked += 1
    # Verify contiguous but 16-byte-misaligned BF16 bias view (handled cleanly via aligned clone)
    x_al = torch.randn((128, 128), generator=rng).bfloat16().cuda().requires_grad_(True)
    w_al = torch.randn((128, 128), generator=rng).bfloat16().cuda().requires_grad_(True)
    b_buf = torch.randn((129,), generator=rng).bfloat16().cuda()
    b_mis = b_buf[1:].detach().requires_grad_(True)
    dy_al = torch.randn((128, 128), generator=rng).bfloat16().cuda()
    y_ref = control_mod.bf16_linear(x_al, w_al, b_mis, kernel='control')
    g_ref = torch.autograd.grad(y_ref, (x_al, w_al, b_mis), dy_al)
    y_cand = cand_mod.bf16_linear(x_al, w_al, b_mis, kernel='control')
    g_cand = torch.autograd.grad(y_cand, (x_al, w_al, b_mis), dy_al)
    if not _bitwise_equal(y_cand, y_ref) or not all(_bitwise_equal(a, b) for a, b in zip(g_cand, g_ref, strict=True)):
        raise AssertionError('misaligned bias view mismatch vs control')
    checked += 1
    return checked


def verify_exact_training_state_vs_control(cand_mod, steps=10, batch=256):
    """Verify exact parameter, gradient, and AdamW state equality after BF16 training."""
    torch.manual_seed(SEED)
    x = torch.randn(batch, 1024, device='cuda')
    ctrl = autoencoder(partial(control_mod.BF16Linear, kernel='control'))
    cand = autoencoder(partial(cand_mod.BF16Linear, kernel='control'))
    cand.load_state_dict(ctrl.state_dict())
    opt_ctrl = torch.optim.AdamW(ctrl.parameters(), lr=LR, eps=EPS)
    opt_cand = torch.optim.AdamW(cand.parameters(), lr=LR, eps=EPS)
    for _ in range(steps):
        train_step(ctrl, opt_ctrl, x)
        train_step(cand, opt_cand, x)
    torch.cuda.synchronize()
    for (name, pc), (_, pk) in zip(ctrl.named_parameters(), cand.named_parameters(), strict=True):
        if not _bitwise_equal(pc, pk):
            raise AssertionError(f'parameter mismatch after {steps} updates: {name}')
        if not _bitwise_equal(pc.grad, pk.grad):
            raise AssertionError(f'gradient mismatch after {steps} updates: {name}')
        sc, sk = opt_ctrl.state[pc], opt_cand.state[pk]
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            if not _bitwise_equal(sc[key], sk[key]):
                raise AssertionError(f'AdamW state[{key}] mismatch after {steps} updates: {name}')
    return steps


def run_existing_suites_against(cand_mod):
    """Run test_linear (including FP16TrainingTests) and test_bf16 against cand_mod."""
    import test_bf16
    import test_linear

    orig_rdna2 = sys.modules.get('rdna2')
    orig_default = cand_mod.DEFAULT_BF16_KERNEL
    orig_bf16_linear = test_bf16.bf16_linear
    orig_BF16Linear = test_bf16.BF16Linear
    orig_DispatchLinear = test_bf16.DispatchLinear
    orig_replace_linear = test_bf16.replace_linear
    orig_dispatch_summary = test_bf16.dispatch_summary
    orig_reset_dispatch_stats = test_bf16.reset_dispatch_stats
    orig_linear = test_linear.linear
    orig_fp16_linear = test_linear.fp16_linear
    try:
        # Isolated candidate directory builds only local linear.so; point its default there.
        cand_mod.DEFAULT_BF16_KERNEL = 'control'
        sys.modules['rdna2'] = cand_mod
        test_bf16.bf16_linear = cand_mod.bf16_linear
        test_bf16.BF16Linear = cand_mod.BF16Linear
        test_bf16.DispatchLinear = cand_mod.DispatchLinear
        test_bf16.replace_linear = cand_mod.replace_linear
        test_bf16.dispatch_summary = cand_mod.dispatch_summary
        test_bf16.reset_dispatch_stats = cand_mod.reset_dispatch_stats
        test_linear.linear = cand_mod.linear
        test_linear.fp16_linear = cand_mod.fp16_linear
        loader = unittest.TestLoader()
        suite = unittest.TestSuite([
            loader.loadTestsFromTestCase(test_linear.LinearTests),
            loader.loadTestsFromTestCase(test_linear.FP16TrainingTests),
            loader.loadTestsFromTestCase(test_bf16.BF16TrainingTests),
        ])
        runner = unittest.TextTestRunner(verbosity=2, stream=sys.stderr)
        res = runner.run(suite)
        if not res.wasSuccessful():
            raise SystemExit(1)
        return res.testsRun
    finally:
        cand_mod.DEFAULT_BF16_KERNEL = orig_default
        if orig_rdna2 is not None:
            sys.modules['rdna2'] = orig_rdna2
        test_bf16.bf16_linear = orig_bf16_linear
        test_bf16.BF16Linear = orig_BF16Linear
        test_bf16.DispatchLinear = orig_DispatchLinear
        test_bf16.replace_linear = orig_replace_linear
        test_bf16.dispatch_summary = orig_dispatch_summary
        test_bf16.reset_dispatch_stats = orig_reset_dispatch_stats
        test_linear.linear = orig_linear
        test_linear.fp16_linear = orig_fp16_linear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=CANDIDATES)
    args = parser.parse_args()
    flags = CANDIDATES[args.variant]
    cfg = EXPECTED_CONFIG[args.variant]
    with tempfile.TemporaryDirectory() as directory:
        cand_mod, lib_path = build(directory, flags)
        isa_info = profile_report.isa(lib_path, expected_config=cfg)
        profile_report.validate_isa_resources(isa_info, cfg)
        exact_cases = verify_exact_vs_control(cand_mod)
        training_steps = verify_exact_training_state_vs_control(cand_mod)
        suite_tests = run_existing_suites_against(cand_mod)
    norm_cfg = profile_report._normalize_config(cfg)
    train_kernels = {
        role: isa_info['kernels'][profile_report._config_key(role, norm_cfg)]
        for role in ('forward', 'dx', 'dw')
    }
    print(json.dumps({
        'variant': args.variant,
        'candidate_flags': list(flags),
        'expected_config': list(cfg),
        'exact_cases_passed': exact_cases,
        'exact_training_state_steps': training_steps,
        'unit_tests_passed': suite_tests,
        'code_object_sha256': isa_info['code_object_sha256'],
        'training_kernels': train_kernels,
    }, indent=2))


if __name__ == '__main__':
    main()
