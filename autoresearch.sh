#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Match the installed rocBLAS/PyTorch code objects. Only affects this process.
export HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0 OMP_NUM_THREADS=2
ulimit -c 0
if [[ ! -f linear.so || linear.hip -nt linear.so || autoresearch.sh -nt linear.so ]]; then
    hipcc -O3 -Wall -Wextra -std=c++17 -fPIC -shared --offload-arch=gfx1030 linear.hip -o linear.so
fi
if [[ ! -f linear_reg8x8.so || linear.hip -nt linear_reg8x8.so || autoresearch.sh -nt linear_reg8x8.so ]]; then
    hipcc -O3 -Wall -Wextra -std=c++17 -fPIC -shared --offload-arch=gfx1030 \
        -DBF16_REG_ROWS=8 -DBF16_REG_COLS=8 linear.hip -o linear_reg8x8.so
fi
run=(uv run --offline --no-project --python /usr/bin/python python -u)
case ${1:-} in
    test) exec "${run[@]}" -m unittest -v test_linear.LinearTests test_linear.FP16TrainingTests test_bf16 test_measurement test_compile ;;
    test-candidate) shift; exec "${run[@]}" test_candidate.py "$@" ;;
    mlp)  exec "${run[@]}" bench_mlp.py ;;
    train) shift; exec "${run[@]}" train_bf16.py "$@" ;;
    copies) exec "${run[@]}" profile_bf16.py --copies ;;
    telemetry) exec "${run[@]}" profile_bf16.py --telemetry ;;
    profile)
        trace=$(mktemp -d)
        trap 'rm -rf -- "$trace"' EXIT
        rocprofv3 --kernel-trace --memory-copy-trace --marker-trace -f csv -d "$trace" \
            -- /usr/bin/python profile_bf16.py >&2
        "${run[@]}" profile_report.py "$trace"
        exit ;;
    sweep) shift; exec "${run[@]}" sweep_bf16.py "$@" ;;
    confirm) shift; exec "${run[@]}" confirm_bf16.py "$@" ;;
    gated) shift; exec "${run[@]}" train_gated_bf16.py "$@" ;;
    small-m) exec "${run[@]}" bench_small_m.py ;;
    transformer) shift; exec "${run[@]}" train_transformer_bf16.py "$@" ;;
esac
exec "${run[@]}" benchmark.py "$@"
