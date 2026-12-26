#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Match the installed rocBLAS/PyTorch code objects unless the user overrides RDNA2_OFFLOAD_ARCH.
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
if [[ -z "${RDNA2_OFFLOAD_ARCH:-}" ]]; then
    export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
    OFFLOAD_ARCH="gfx1030"
else
    OFFLOAD_ARCH="$RDNA2_OFFLOAD_ARCH"
fi
ulimit -c 0
if [[ "$OFFLOAD_ARCH" == "gfx1030" ]]; then
    CTRL_LIB="linear.so"
    OPT_LIB="linear_reg8x8.so"
    M128_LIB="linear_m128.so"
else
    CTRL_LIB="linear_${OFFLOAD_ARCH}.so"
    OPT_LIB="linear_reg8x8_${OFFLOAD_ARCH}.so"
    M128_LIB="linear_m128_${OFFLOAD_ARCH}.so"
fi
if [[ ! -f "$CTRL_LIB" || linear.hip -nt "$CTRL_LIB" || autoresearch.sh -nt "$CTRL_LIB" ]]; then
    hipcc -O3 -Wall -Wextra -std=c++17 -fPIC -shared "--offload-arch=$OFFLOAD_ARCH" linear.hip -o "$CTRL_LIB"
fi
if [[ ! -f "$OPT_LIB" || linear.hip -nt "$OPT_LIB" || autoresearch.sh -nt "$OPT_LIB" ]]; then
    hipcc -O3 -Wall -Wextra -std=c++17 -fPIC -shared "--offload-arch=$OFFLOAD_ARCH" \
        -DBF16_REG_ROWS=8 -DBF16_REG_COLS=8 linear.hip -o "$OPT_LIB"
fi
if [[ ! -f "$M128_LIB" || linear.hip -nt "$M128_LIB" || autoresearch.sh -nt "$M128_LIB" ]]; then
    hipcc -O3 -Wall -Wextra -std=c++17 -fPIC -shared "--offload-arch=$OFFLOAD_ARCH" \
        -DBF16_ROWS=128 -DBF16_REG_ROWS=8 -DBF16_REG_COLS=8 -DBF16_VEC_EPILOGUE=1 -DBF16_MIN_WAVES_PER_EU=6 \
        linear.hip -o "$M128_LIB"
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
