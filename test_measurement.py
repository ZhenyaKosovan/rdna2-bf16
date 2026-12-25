"""Pure-Python regression tests for BF16 measurement, telemetry and ISA parsing."""

import json
import math
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import confirm_bf16
import profile_bf16
import profile_report
import sweep_bf16
import train_bf16
import train_gated_bf16

ROOT = Path(__file__).resolve().parent


def _make_round_windows(durations_ms, *, reverse_start=False, steps=5):
    """Build synthetic contiguous non-overlapping round windows and times dict."""
    times = {'control': [], 'candidate': []}
    windows = []
    t_ns = 10_000_000
    for i, (ctrl_ms, cand_ms) in enumerate(durations_ms):
        order = ['control', 'candidate']
        if (i % 2 == 1) != reverse_start:
            order.reverse()
        for key in order:
            step_ms = ctrl_ms if key == 'control' else cand_ms
            dur_ns = round(step_ms * steps * 1e6)
            windows.append((i, key, t_ns, t_ns + dur_ns))
            times[key].append(dur_ns / (steps * 1e6))
            t_ns += dur_ns + 500_000  # 0.5 ms gap between windows
    return windows, times


def _samples_for_windows(windows, sclk_fn, interval_ms=5.0):
    """Generate synthetic hwmon samples inside each window."""
    raw = []
    step_ns = round(interval_ms * 1e6)
    read_ns = 300_000
    for round_idx, backend, start, end in windows:
        t = start + 1_000_000
        j = 0
        while t + read_ns <= end - 1_000_000:
            sclk = sclk_fn(round_idx, backend, j, (t - start) / (end - start))
            raw.append((t, t + read_ns, {
                'sclk_mhz': sclk,
                'mclk_mhz': 875.0,
                'junction_c': 53.0,
                'power_w': 27.0,
            }))
            t += step_ns
            j += 1
    return raw


class MeasurementTests(unittest.TestCase):
    def test_measure_recorder_alternating_orders(self):
        for reverse_start in (False, True):
            with self.subTest(reverse_start=reverse_start):
                calls = []
                ops = {
                    'control': lambda: calls.append('control'),
                    'candidate': lambda: calls.append('candidate'),
                }
                rec = []
                with patch.object(train_bf16.torch.cuda, 'synchronize', lambda: None):
                    times, _ = train_bf16.measure(ops, recorder=rec, reverse_start=reverse_start)
                self.assertEqual(len(rec), 2 * train_bf16.ROUNDS)
                self.assertEqual(calls.count('control'), 45)
                self.assertEqual(calls.count('candidate'), 45)
                sweep_bf16.validate_recorder(rec, times, reverse_start=reverse_start)
                expected_first = 'candidate' if reverse_start else 'control'
                self.assertEqual(rec[0][1], expected_first)
                self.assertEqual(rec[2][1], 'control' if reverse_start else 'candidate')
                # Wrong reverse_start flag must fail alternation check
                with self.assertRaises(ValueError):
                    sweep_bf16.validate_recorder(rec, times, reverse_start=not reverse_start)
                # Diagnostic steps_per_round=16 also validates consistently (5 + 8*16 = 133 calls each)
                calls.clear()
                rec16 = []
                with patch.object(train_bf16.torch.cuda, 'synchronize', lambda: None):
                    times16, _ = train_bf16.measure(ops, recorder=rec16, reverse_start=reverse_start, steps=16)
                self.assertEqual(calls.count('control'), 133)
                self.assertEqual(calls.count('candidate'), 133)
                sweep_bf16.validate_recorder(rec16, times16, steps=16, reverse_start=reverse_start)

    def test_validate_update_step_count_bounds(self):
        # Verify validate_update rejects 132 or 134 updates when expecting 133
        p = train_bf16.torch.nn.Parameter(train_bf16.torch.ones(4, dtype=train_bf16.torch.float32))
        p.grad = train_bf16.torch.ones(4, dtype=train_bf16.torch.float32)
        model = train_bf16.torch.nn.Module()
        model.register_parameter('w', p)

        class DummyOpt:
            def __init__(self, step_val):
                self.state = {
                    p: {
                        'step': train_bf16.torch.tensor(float(step_val)),
                        'exp_avg': train_bf16.torch.ones(4),
                        'exp_avg_sq': train_bf16.torch.ones(4),
                    }
                }

        ok = train_bf16.validate_update(model, DummyOpt(133), 1.0, 0.5, expected_steps=133)
        self.assertEqual(ok['updates'], 133)
        for bad in (132, 134):
            with self.assertRaises(RuntimeError):
                train_bf16.validate_update(model, DummyOpt(bad), 1.0, 0.5, expected_steps=133)

    def test_validate_recorder_rejects_broken_alternation(self):
        # Eight consecutive control-first rounds violate alternation
        times = {'control': [16.0] * 8, 'candidate': [16.0] * 8}
        windows = []
        t = 10_000_000
        dur = 80_000_000
        for i in range(8):
            windows.append((i, 'control', t, t + dur))
            t += dur + 1_000_000
            windows.append((i, 'candidate', t, t + dur))
            t += dur + 1_000_000
        with self.assertRaises(ValueError):
            sweep_bf16.validate_recorder(windows, times, reverse_start=False)

    def test_boundary_crossing_sample_excluded(self):
        windows, times = _make_round_windows([(16.0, 16.0)] * 8)
        _, _, s0, e0 = windows[0]
        _, _, s1, e1 = windows[1]
        raw = [
            (s0 - 100_000, s0 + 100_000, {'sclk_mhz': 700.0, 'mclk_mhz': 875.0, 'junction_c': 50.0, 'power_w': 27.0}),
            (e0 - 100_000, e0 + 100_000, {'sclk_mhz': 700.0, 'mclk_mhz': 875.0, 'junction_c': 50.0, 'power_w': 27.0}),
            (s1 + 1_000_000, s1 + 1_300_000, {'sclk_mhz': 720.0, 'mclk_mhz': 875.0, 'junction_c': 50.0, 'power_w': 27.0}),
        ]
        entries, by_round, _ = sweep_bf16.summarize_telemetry(windows, raw)
        self.assertEqual(entries[0]['samples'], 0)
        self.assertEqual(entries[1]['samples'], 1)
        cm = sweep_bf16.clock_matched_summary(times, by_round)
        self.assertEqual(cm['status'], 'insufficient_pairs')
        self.assertIn('insufficient_samples', cm['pair_diagnostics'][0]['reasons'])
        self.assertIsNone(cm['step_reduction_pct'])

    def test_zero_or_invalid_sclk_never_matched(self):
        for bad_val in (0.0, -10.0, float('nan'), float('inf')):
            with self.subTest(bad_val=bad_val):
                windows, times = _make_round_windows([(16.0, 16.0)] * 8)
                raw = _samples_for_windows(windows, lambda r, b, j, frac, v=bad_val: v)
                entries, by_round, raw_out = sweep_bf16.summarize_telemetry(windows, raw)
                # Ensure strict JSON serialization succeeds even with nonfinite raw input
                json.dumps({'entries': entries, 'raw': raw_out}, allow_nan=False)
                self.assertIsNone(entries[0]['sclk_time_weighted_mean_mhz'])
                cm = sweep_bf16.clock_matched_summary(times, by_round)
                self.assertEqual(cm['count'], 0)
                self.assertEqual(cm['status'], 'insufficient_pairs')
                for diag in cm['pair_diagnostics']:
                    self.assertFalse(diag['matched'])
                    self.assertIn('invalid_clock', diag['reasons'])

    def test_insufficient_span_and_excess_gap_rejected(self):
        windows, times = _make_round_windows([(16.0, 16.0)] * 8)
        # 6 samples clustered in first 25 ms of an 80 ms window -> insufficient span
        raw_clustered = []
        for _, _, s, _ in windows:
            for j in range(6):
                t = s + 1_000_000 + j * 4_000_000
                raw_clustered.append((t, t + 200_000, {
                    'sclk_mhz': 720.0, 'mclk_mhz': 875.0, 'junction_c': 53.0, 'power_w': 27.0,
                }))
        _, by_round, _ = sweep_bf16.summarize_telemetry(windows, raw_clustered)
        cm = sweep_bf16.clock_matched_summary(times, by_round)
        self.assertEqual(cm['count'], 0)
        self.assertIn('insufficient_sample_span', cm['pair_diagnostics'][0]['reasons'])

        # 6 samples spanning 90% of window but with a 40 ms internal gap -> excess_sample_gap
        raw_gapped = []
        for _, _, s, _ in windows:
            for offset_ms in (2, 7, 12, 55, 65, 75):
                t = s + offset_ms * 1_000_000
                raw_gapped.append((t, t + 200_000, {
                    'sclk_mhz': 720.0, 'mclk_mhz': 875.0, 'junction_c': 53.0, 'power_w': 27.0,
                }))
        _, by_round_gap, _ = sweep_bf16.summarize_telemetry(windows, raw_gapped)
        cm_gap = sweep_bf16.clock_matched_summary(times, by_round_gap)
        self.assertEqual(cm_gap['count'], 0)
        self.assertIn('excess_sample_gap', cm_gap['pair_diagnostics'][0]['reasons'])
        self.assertNotIn('insufficient_sample_span', cm_gap['pair_diagnostics'][0]['reasons'])

    def test_identical_oscillating_clocks_matched(self):
        windows, times = _make_round_windows([(16.2, 16.0)] * 8)
        # Large ~200 MHz intra-window oscillation with identical average clock.
        raw = _samples_for_windows(
            windows,
            lambda r, b, j, frac: 720.0 + 100.0 * math.sin(2 * math.pi * frac),
        )
        _, by_round, _ = sweep_bf16.summarize_telemetry(windows, raw)
        cm = sweep_bf16.clock_matched_summary(times, by_round)
        self.assertEqual(cm['status'], 'ok')
        self.assertEqual(cm['count'], 8)
        self.assertGreater(by_round[0]['control']['sclk_spread_pct'], 20.0)
        self.assertAlmostEqual(cm['step_reduction_pct'], 100 * (1 - 16.0 / 16.2), places=3)

    def test_different_average_clock_regimes_rejected(self):
        windows, times = _make_round_windows([(16.0, 15.0)] * 8)
        raw = _samples_for_windows(
            windows,
            lambda r, b, j, frac: 700.0 if b == 'control' else 780.0,
        )
        _, by_round, _ = sweep_bf16.summarize_telemetry(windows, raw)
        cm = sweep_bf16.clock_matched_summary(times, by_round)
        self.assertEqual(cm['count'], 0)
        self.assertEqual(cm['status'], 'insufficient_pairs')
        for diag in cm['pair_diagnostics']:
            self.assertIn('pair_clock_mismatch', diag['reasons'])
            self.assertGreater(diag['pair_sclk_signed_diff_pct'], 10.0)

    def test_single_matched_pair_and_single_order_null_estimates(self):
        # Case 1: Only round 0 matches -> insufficient_pairs
        windows, times = _make_round_windows([(16.0, 15.0)] * 8)
        raw = _samples_for_windows(
            windows,
            lambda r, b, j, frac: 720.0 if (r == 0 or b == 'control') else 820.0,
        )
        _, by_round, _ = sweep_bf16.summarize_telemetry(windows, raw)
        cm = sweep_bf16.clock_matched_summary(times, by_round)
        self.assertEqual(cm['count'], 1)
        self.assertEqual(cm['status'], 'insufficient_pairs')
        self.assertIsNone(cm['step_reduction_pct'])
        self.assertIsNone(cm['wins'])

        # Case 2: Only even rounds (control_first) match -> 4 pairs but single_order_only
        raw2 = _samples_for_windows(
            windows,
            lambda r, b, j, frac: 720.0 if (r % 2 == 0 or b == 'control') else 820.0,
        )
        _, by_round2, _ = sweep_bf16.summarize_telemetry(windows, raw2)
        cm2 = sweep_bf16.clock_matched_summary(times, by_round2)
        self.assertEqual(cm2['count'], 4)
        self.assertEqual(cm2['status'], 'single_order_only')
        self.assertIsNone(cm2['step_reduction_pct'])

    def test_sampler_worker_exception_propagates(self):
        def boom():
            raise ValueError('corrupt sysfs value')

        with self.assertRaises(RuntimeError) as ctx:
            with profile_bf16.sample_hwmon(0.002, hwmon_path='/tmp', reader=boom):
                time.sleep(0.02)
        self.assertIn('corrupt sysfs value', str(ctx.exception))

    def test_isa_parsing_validation(self):
        def block(rows, a, b, rr, rc, unroll, pf=0, vgpr=48):
            sym = (
                f'_ZN12_GLOBAL__N_111linear_tileILi{rows}ELb{a}ELb{b}'
                f'E12hip_bfloat16Li{rr}ELi{rc}ELi{unroll}ELb{pf}EEEv'
            )
            note = (
                f'  - .args:\n'
                f'    .name: {sym}\n'
                f'    .vgpr_count: {vgpr}\n'
                f'    .sgpr_count: 20\n'
                f'    .vgpr_spill_count: 0\n'
                f'    .sgpr_spill_count: 0\n'
                f'    .group_segment_fixed_size: 8704\n'
                f'    .private_segment_fixed_size: 0\n'
                f'    .wavefront_size: 32\n'
                f'    .max_flat_workgroup_size: 64\n'
            )
            dis = (
                f'0000000000000000 <{sym}>:\n'
                f'\tds_read_b128 v[0:3], v4\n'
                f'\ts_waitcnt lgkmcnt(0)\n'
                f'\tv_fmac_f32_e32 v0, v1, v2\n'
                f'\ts_barrier\n'
            )
            return note, dis

        parts = [
            block(32, 0, 0, 4, 4, 4, 0, 52),  # inference tile32
            block(64, 0, 0, 4, 4, 4, 0, 47),  # inference tile64
            block(64, 0, 0, 8, 8, 4, 0, 96),  # reg8x8 forward
            block(64, 0, 1, 8, 8, 4, 0, 98),  # reg8x8 dx
            block(64, 1, 1, 8, 8, 4, 0, 99),  # reg8x8 dw
        ]
        notes = '\n'.join(n for n, _ in parts)
        text = '\n'.join(d for _, d in parts)
        parsed = profile_report.parse_isa(
            notes, text, expected_config=(64, 8, 8, 4, False), code_object_sha256='abc'
        )
        fwd = parsed['kernels']['forward_r64_rr8_rc8_u4_pf0']
        self.assertEqual(fwd['vgpr_count'], 96)
        self.assertEqual(fwd['reg_cols'], 8)
        self.assertFalse(fwd['lds_prefetch'])
        self.assertEqual(fwd['wavefront_size'], 32)
        self.assertEqual(fwd['max_flat_workgroup_size'], 64)
        self.assertEqual(fwd['static_instructions']['s_waitcnt'], 1)
        self.assertEqual(parsed['kernels']['forward_r64_rr4_rc4_u4_pf0']['vgpr_count'], 47)
        profile_report.validate_isa_resources(parsed, (64, 8, 8, 4, False))
        # Resource validator rejects register spills or wrong workgroup size
        bad_spill = json.loads(json.dumps(parsed))
        bad_spill['kernels']['dx_r64_rr8_rc8_u4_pf0']['vgpr_spill_count'] = 1
        with self.assertRaises(ValueError):
            profile_report.validate_isa_resources(bad_spill, (64, 8, 8, 4, False))
        bad_wg = json.loads(json.dumps(parsed))
        bad_wg['kernels']['dw_r64_rr8_rc8_u4_pf0']['max_flat_workgroup_size'] = 128
        with self.assertRaises(ValueError):
            profile_report.validate_isa_resources(bad_wg, (64, 8, 8, 4, False))
        # Wrong register columns rejected
        with self.assertRaises(ValueError):
            profile_report.parse_isa(notes, text, expected_config=(64, 8, 4, 4, False))
        # Wrong prefetch flag rejected
        with self.assertRaises(ValueError):
            profile_report.parse_isa(notes, text, expected_config=(64, 8, 8, 4, True))
        # Missing backward role rejected
        no_dw_notes = '\n'.join(n for n, _ in parts[:-1])
        with self.assertRaises(ValueError):
            profile_report.parse_isa(no_dw_notes, text, expected_config=(64, 8, 8, 4, False))
        # Duplicate symbol key rejected
        dup_notes = notes + '\n' + parts[2][0]
        with self.assertRaises(ValueError):
            profile_report.parse_isa(dup_notes, text, expected_config=(64, 8, 8, 4, False))

    def test_replay_control_aa_json(self):
        aa_path = ROOT / 'results/bf16/phase3/control-aa.json'
        if not aa_path.exists():
            self.skipTest('control-aa.json not present')
        data = json.loads(aa_path.read_text())
        run1024 = [r for r in data['runs'] if r['batch'] == 1024][0]
        windows = [
            (rt['round'], rt['backend'], rt['start_ns'], rt['end_ns'])
            for rt in run1024['round_telemetry']
        ]
        raw = [
            (s['start_ns'], s['end_ns'], {
                k: s[k] for k in ('sclk_mhz', 'mclk_mhz', 'junction_c', 'power_w')
            })
            for s in run1024['raw_samples']
        ]
        sweep_bf16.validate_recorder(windows, run1024['round_ms'])
        _, by_round, _ = sweep_bf16.summarize_telemetry(windows, raw)
        cm = sweep_bf16.clock_matched_summary(run1024['round_ms'], by_round)
        self.assertEqual(cm['status'], 'ok')
        self.assertGreaterEqual(cm['count'], 6)
        self.assertLess(abs(cm['step_reduction_pct']), 1.5)

    def test_replay_calibration_v2_artifacts(self):
        expected = [
            ('results/bf16/phase3/control-aa-1024-1.json', False, 7, [2]),
            ('results/bf16/phase3/control-aa-1024-2.json', True, 8, []),
            ('results/bf16/phase3/control-aa-1024-3.json', False, 7, [0]),
        ]
        for rel, rev, exp_count, exp_dropped in expected:
            path = ROOT / rel
            if not path.exists():
                self.skipTest(f'{rel} not present')
            data = json.loads(path.read_text())
            run = data['runs'][0]
            windows = [
                (rt['round'], rt['backend'], rt['start_ns'], rt['end_ns'])
                for rt in run['round_telemetry']
            ]
            raw = [
                (s['start_ns'], s['end_ns'], {
                    k: s[k] for k in ('sclk_mhz', 'mclk_mhz', 'junction_c', 'power_w')
                })
                for s in run['raw_samples']
            ]
            sweep_bf16.validate_recorder(windows, run['round_ms'], reverse_start=rev)
            _, by_round, _ = sweep_bf16.summarize_telemetry(windows, raw)
            cm = sweep_bf16.clock_matched_summary(run['round_ms'], by_round)
            self.assertEqual(cm['status'], 'ok')
            self.assertEqual(cm['count'], exp_count)
            dropped = [p['round'] for p in cm['pair_diagnostics'] if not p['matched']]
            self.assertEqual(dropped, exp_dropped)

    def test_replay_diag16_artifact(self):
        cases = [
            ('results/bf16/phase3/reg8-battery-diag16-1024-1.json', False, 7, 7),
            ('results/bf16/phase3/reg8x8-battery-diag16-1024-1.json', False, 4, 4),
            ('results/bf16/phase3/reg8x8-battery-diag16-1024-2.json', True, 5, 5),
            ('results/bf16/phase3/reg8x8-battery-diag16-1024-3.json', False, 6, 6),
            ('results/bf16/phase3/lds_prefetch-battery-diag16-1024-1.json', False, 7, 0),
            ('results/bf16/phase3/lds_prefetch-battery-diag16-1024-2.json', True, 7, 0),
        ]
        for rel, rev, exp_count, exp_wins in cases:
            path = ROOT / rel
            if not path.exists():
                self.skipTest(f'{rel} not present')
            with self.subTest(artifact=rel):
                data = json.loads(path.read_text())
                self.assertEqual(data['protocol'], 'diagnostic_16_steps_per_round')
                self.assertEqual(data['steps_per_round'], 16)
                run = data['runs'][0]
                windows = [
                    (rt['round'], rt['backend'], rt['start_ns'], rt['end_ns'])
                    for rt in run['round_telemetry']
                ]
                raw = [
                    (s['start_ns'], s['end_ns'], {
                        k: s[k] for k in ('sclk_mhz', 'mclk_mhz', 'junction_c', 'power_w')
                    })
                    for s in run['raw_samples']
                ]
                sweep_bf16.validate_recorder(windows, run['round_ms'], steps=16, reverse_start=rev)
                _, by_round, _ = sweep_bf16.summarize_telemetry(windows, raw, steps=16)
                cm = sweep_bf16.clock_matched_summary(run['round_ms'], by_round)
                self.assertEqual(cm['status'], 'ok')
                self.assertEqual(cm['count'], exp_count)
                self.assertEqual(cm['wins'], exp_wins)
                self.assertAlmostEqual(cm['step_reduction_pct'], run['clock_matched']['step_reduction_pct'], places=6)

    def test_three_backend_schedule_pair_balance(self):
        # Across all 6 starting perms, every pair appears equally often in both relative orders
        for sp in range(6):
            sched = confirm_bf16.build_schedule(sp, rounds=8)
            self.assertEqual(len(sched), 8)
            self.assertEqual(len(set(sched[:6])), 6)
            for a, b in (('stock', 'control'), ('stock', 'candidate'), ('control', 'candidate')):
                a_before_b = sum(p.index(a) < p.index(b) for p in sched)
                self.assertEqual(a_before_b, 4)
        # Middle positions across perms (0, 3, 4) are balanced (8, 8, 8)
        mids = [p[1] for sp in (0, 3, 4) for p in confirm_bf16.build_schedule(sp, rounds=8)]
        for k in ('stock', 'control', 'candidate'):
            self.assertEqual(mids.count(k), 8)

    def test_gated_cli_validation(self):
        with self.assertRaises(SystemExit):
            train_gated_bf16.parse_args(['reg8x8', '--validate-only', '--benchmark-only'])
        with self.assertRaises(SystemExit):
            train_gated_bf16.parse_args(['reg8x8', '--steps-per-round', '0'])
        with self.assertRaises(SystemExit):
            train_gated_bf16.parse_args(['reg8x8', '--sample-interval-ms', 'nan'])


if __name__ == '__main__':
    unittest.main()
