"""Summarize matched BF16 training JSON files without importing torch or HIP."""

import argparse
import json
from pathlib import Path
from statistics import median, quantiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    paths = parser.parse_args().paths
    if len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("duplicate results file")
    runs = [json.loads(p.read_text()) for p in paths]
    keys = ("precision", "gpu", "arch", "torch", "hip", "profile", "seed", "batch",
            "widths", "adamw", "warmup", "rounds", "steps_per_round")
    for path, run in zip(paths, runs, strict=True):
        if run.get("precision") != "bf16" or not {"stock", "adapter"} <= run.keys():
            parser.error(f"{path}: expected paired BF16 training results")
        if any(run[key] != runs[0][key] for key in keys):
            parser.error(f"{path}: experiment settings differ")
        for name in ("stock", "adapter"):
            if run[name]["updates"] != run["warmup"] + run["rounds"] * run["steps_per_round"]:
                parser.error(f"{path}: incomplete training run")

    print(f"BF16 | {runs[0]['gpu']} | {len(runs)} runs | median [Q1, Q3] in ms")
    for phase in ("step", "backward"):
        samples = {}
        for name in ("stock", "adapter"):
            values = [t for run in runs for t in run[name][phase + "_ms"]]
            if len(values) != len(runs) * runs[0]["rounds"]:
                parser.error("incomplete round measurements")
            samples[name] = values
            q1, med, q3 = quantiles(values, n=4, method="inclusive")
            print(f"{phase:8} {name:7} {med:7.2f} [{q1:.2f}, {q3:.2f}]")
        a, b = samples["stock"], samples["adapter"]
        wins = sum(y < x for x, y in zip(a, b, strict=True))
        print(f"  stock / adapter: {median(a)/median(b):.2f}x, adapter faster in {wins}/{len(a)} rounds")
    for name in ("stock", "adapter"):
        loss = median(run[name]["final_mse"] for run in runs)
        peak = max(run[name]["backward_peak_extra_bytes"] for run in runs) / 2**20
        print(f"{name:7} final MSE {loss:.8f}, peak extra backward allocations {peak:.3f} MiB")
    error = max(max(run["adapter_relative_l2"].values()) for run in runs)
    print(f"Largest initial relative L2 error: {error:.4%}")


if __name__ == "__main__":
    main()
