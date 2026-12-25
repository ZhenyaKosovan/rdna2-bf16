// Build: hipcc -O2 --offload-arch=gfx1032 --offload-arch=gfx1035 probe.hip -o probe
// Run:   env -u HSA_OVERRIDE_GFX_VERSION ./probe
// Assembly: hipcc -O2 --offload-arch=gfx1032 --cuda-device-only -S probe.hip -o probe.s
// This is a correctness probe, not a tuned replacement for rocBLAS.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using BF16 = hip_bfloat16;
static_assert(sizeof(BF16) == 2);
constexpr int M = 65, N = 67, K = 33;

struct Matrices {
    BF16 a[M][K], b[K][N], c[M][N];
};

__global__ void matmul(Matrices* m) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    // Widen in registers. No FP32 copies of the tensors in GPU memory.
    float sum = 0;
    for (int k = 0; k < K; ++k)
        sum = fmaf(float(m->a[row][k]), float(m->b[k][col]), sum);
    m->c[row][col] = BF16(sum);
}

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

int main() {
    Matrices host{};
    std::mt19937 rng(1769);
    std::uniform_real_distribution<float> sample(-3, 3);
    for (auto& row : host.a)
        for (auto& x : row) x = sample(rng);
    for (auto& row : host.b)
        for (auto& x : row) x = sample(rng);

    // C[0][0] must be 1. Converting the operands to FP16 would lose both.
    for (auto& x : host.a[0]) x = 0.0f;
    host.a[0][0] = 0x1p40f;
    host.b[0][0] = 0x1p-40f;
    BF16 expected[M][N];
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0;
            for (int k = 0; k < K; ++k)
                sum = std::fma(float(host.a[i][k]), float(host.b[k][j]), sum);
            expected[i][j] = BF16(sum);
        }
    }

    int count = 0;
    check(hipGetDeviceCount(&count));
    if (!count) return 1;
    bool passed = true;
    for (int id = 0; id < count; ++id) {
        check(hipSetDevice(id));
        hipDeviceProp_t props{};
        check(hipGetDeviceProperties(&props, id));
        Matrices* gpu = nullptr;
        check(hipMalloc(&gpu, sizeof(host)));
        check(hipMemset(gpu, 0, sizeof(host)));
        check(hipMemcpy(gpu->a, host.a, sizeof(host.a), hipMemcpyHostToDevice));
        check(hipMemcpy(gpu->b, host.b, sizeof(host.b), hipMemcpyHostToDevice));
        const dim3 grid((N + 15) / 16, (M + 15) / 16);
        matmul<<<grid, dim3(16, 16)>>>(gpu);
        check(hipGetLastError());
        check(hipMemcpy(host.c, gpu->c, sizeof(host.c), hipMemcpyDeviceToHost));
        check(hipFree(gpu));

        int mismatch = 0;
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j)
                mismatch += host.c[i][j].data != expected[i][j].data;
        const float range_test = float(host.c[0][0]);
        std::printf("%s [%s]: %d/%d bit mismatches, 2^40 * 2^-40 = %g\n",
                    props.name, props.gcnArchName, mismatch, M * N, range_test);
        passed &= mismatch == 0 && range_test == 1.0f;
    }
    return passed ? 0 : 1;
}
