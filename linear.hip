// Small-batch linear: X[M,K] @ W[N,K]^T -> Y[M,N]. No weight preprocessing.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <type_traits>

namespace {
constexpr int wave = 32; // RDNA 2 with the default wavefront size
constexpr int waves_per_block = 4;
constexpr int threads = wave * waves_per_block;

// A 16-byte vector load holds eight BF16 values. Widen them exactly in registers.
struct alignas(16) Pack {
    unsigned word[4];
};

__device__ __forceinline__ void unpack(Pack p, float (&v)[8]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[2 * j] = __uint_as_float(p.word[j] << 16);
        v[2 * j + 1] = __uint_as_float(p.word[j] & 0xffff0000u);
    }
}

template<int Rows, int Cols>
__global__ __launch_bounds__(threads) void linear_wave(
    const Pack* __restrict__ x, const Pack* __restrict__ w,
    hip_bfloat16* __restrict__ y, int n, int stride) {
    const int lane = threadIdx.x % wave;
    const int col = (blockIdx.x * waves_per_block + threadIdx.x / wave) * Cols;
    const int row = blockIdx.y * Rows;
    if (col >= n) return;

    float acc[Rows][Cols] = {};
    for (int p = lane; p < stride; p += wave) {
        float weight[Cols][8];
#pragma unroll
        for (int j = 0; j < Cols; ++j)
            unpack(w[(col + j) * stride + p], weight[j]);
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            float input[8];
            unpack(x[(row + i) * stride + p], input);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
#pragma unroll
                for (int j = 0; j < Cols; ++j)
                    acc[i][j] = fmaf(input[t], weight[j][t], acc[i][j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
#pragma unroll
        for (int j = 0; j < Cols; ++j) {
            float sum = acc[i][j];
#pragma unroll
            for (int d = wave / 2; d; d >>= 1)
                sum += __shfl_down(sum, d, wave);
            if (lane == 0) y[(row + i) * n + col + j] = hip_bfloat16(sum);
        }
    }
}

template<int Rows, int Cols>
void launch(const Pack* x, const Pack* w, hip_bfloat16* y,
            int m, int n, int k, hipStream_t stream) {
    constexpr int width = Cols * waves_per_block;
    const dim3 grid((n + width - 1) / width, m / Rows);
    linear_wave<Rows, Cols><<<grid, threads, 0, stream>>>(x, w, y, n, k / 8);
}

// For larger batches, transpose packed pairs into LDS and reuse them across
// a block of Rows x 64 outputs. Each lane accumulates a 4x4 patch in FP32.
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

// A normal operand is [output, reduction]. For [reduction, output], a
// subgroup reads two consecutive rows of Span halves, four columns per lane.
// Keep the raw loads separate from the shuffle so we can prefetch the next tile.
template<bool Transposed, int Span>
__device__ __forceinline__ Pack load_pack(const Pack* src, int first, int width,
                                          int stride, int base) {
    const int tid = threadIdx.x;
    if constexpr (!Transposed) {
        return src[(first + tid / 4) * stride + base + tid % 4];
    } else {
        constexpr int lanes = Span / 4;
        const int row = base * 8 + 2 * (tid / lanes);
        const auto* ptr = reinterpret_cast<const uint2*>(src) +
                          row * (width / 4) + first / 4 + tid % lanes;
        const uint2 even = ptr[0], odd = ptr[width / 4];
        return {{even.x, even.y, odd.x, odd.y}};
    }
}

template<bool Transposed, int Span, int Pitch>
__device__ __forceinline__ void stage_pack(unsigned (*dst)[Pitch], int offset, Pack p) {
    const int tid = threadIdx.x;
    if constexpr (!Transposed) {
#pragma unroll
        for (int t = 0; t < 4; ++t) dst[4 * (tid % 4) + t][offset + tid / 4] = p.word[t];
    } else {
        // Interleave even/odd reduction rows. LDS now has the same packed
        // pairs as a pre-transposed matrix, without writing one to VRAM.
        constexpr int lanes = Span / 4;
        unsigned* group = &dst[tid / lanes][offset + 4 * (tid % lanes)];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned even = p.word[j], odd = p.word[j + 2];
            group[2 * j] = __builtin_amdgcn_perm(odd, even, 0x05040100);
            group[2 * j + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302);
        }
    }
}

template<int Rows, bool TransX, bool TransW, typename T, int RegRows = 4, int Unroll = 4>
__global__ __launch_bounds__(Rows * 16 / RegRows) void linear_tile(
    const Pack* __restrict__ x, const Pack* __restrict__ w,
    T* __restrict__ y, int n, int stride, const T* bias) {
    constexpr int tile_k = 32;
    // A group of 4 threads stages 32 halves. Every pass loads Span rows,
    // including the two-pass case for a 128-thread workgroup and 64 columns.
    constexpr int span = Rows * 4 / RegRows;
    static_assert((Rows == 32 || Rows == 64) && (RegRows == 4 || RegRows == 8));
    constexpr int xloads = Rows / span, wloads = 64 / span;
    __shared__ unsigned xs[tile_k / 2][Rows + 4];
    __shared__ unsigned ws[tile_k / 2][64 + 4];
    const int tid = threadIdx.x;
    const int top = blockIdx.y * Rows, left = blockIdx.x * 64;
    const int i0 = tid / 16 * RegRows, j0 = tid % 16 * 4;
    const int m = gridDim.y * Rows;
    Pack a[xloads], b[wloads];
#pragma unroll
    for (int l = 0; l < xloads; ++l)
        a[l] = load_pack<TransX, span>(x, top + l * span, m, stride, 0);
#pragma unroll
    for (int l = 0; l < wloads; ++l)
        b[l] = load_pack<TransW, span>(w, left + l * span, n, stride, 0);
    float acc[RegRows][4] = {};
    for (int base = 0; base < stride; base += 4) {
#pragma unroll
        for (int l = 0; l < xloads; ++l) stage_pack<TransX, span>(xs, l * span, a[l]);
#pragma unroll
        for (int l = 0; l < wloads; ++l) stage_pack<TransW, span>(ws, l * span, b[l]);
        __syncthreads();
        // Have the next global loads in flight during this tile's arithmetic.
        if (base + 4 < stride) {
#pragma unroll
            for (int l = 0; l < xloads; ++l)
                a[l] = load_pack<TransX, span>(x, top + l * span, m, stride, base + 4);
#pragma unroll
            for (int l = 0; l < wloads; ++l)
                b[l] = load_pack<TransW, span>(w, left + l * span, n, stride, base + 4);
        }
#pragma clang loop unroll_count(Unroll)
        for (int t = 0; t < tile_k / 2; ++t) {
            unsigned ax[RegRows], bw[4];
#pragma unroll
            for (int i = 0; i < RegRows; ++i) ax[i] = xs[t][i0 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) bw[j] = ws[t][j0 + j];
            if constexpr (std::is_same_v<T, _Float16>) {
                // RDNA 2: two native FP16 products per FP32 accumulator update.
#pragma unroll
                for (int i = 0; i < RegRows; ++i) {
                    const auto u = __builtin_bit_cast(HalfPair, ax[i]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const auto v = __builtin_bit_cast(HalfPair, bw[j]);
                        acc[i][j] = __builtin_amdgcn_fdot2(u, v, acc[i][j], false);
                    }
                }
            } else {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int i = 0; i < RegRows; ++i) {
                        const float u = __uint_as_float(h ? ax[i] & 0xffff0000u : ax[i] << 16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float v = __uint_as_float(h ? bw[j] & 0xffff0000u : bw[j] << 16);
                            acc[i][j] = fmaf(u, v, acc[i][j]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RegRows; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = left + j0 + j;
            float value = acc[i][j];
            if (bias) value += float(bias[col]);
            y[(top + i0 + i) * n + col] = T(value);
        }
}

// Compile-time knobs for isolated benchmark builds. Defaults match the control.
#ifndef BF16_ROWS
#define BF16_ROWS 64
#endif
#ifndef BF16_REG_ROWS
#define BF16_REG_ROWS 4
#endif
#ifndef BF16_UNROLL
#define BF16_UNROLL 4
#endif

template<bool TransX, bool TransW, typename T>
void project(const Pack* a, const Pack* b, T* out, int m, int n, int k,
             hipStream_t stream, const T* bias = nullptr) {
    constexpr bool bf = std::is_same_v<T, hip_bfloat16>;
    constexpr int rows = bf ? BF16_ROWS : 64, reg = bf ? BF16_REG_ROWS : 4;
    constexpr int unroll = bf ? BF16_UNROLL : 4;
    const dim3 grid(n / 64, m / rows);
    linear_tile<rows, TransX, TransW, T, reg, unroll><<<grid, rows * 16 / reg, 0, stream>>>(
        a, b, out, n, k / 8, bias);
}

// One launch path for training. T determines the packed representation, math,
// bias conversion and final rounding; layouts and stream handling are shared.
template<typename T>
int train_forward(const Pack* x, const Pack* w, const T* bias,
                  T* y, int m, int n, int k, hipStream_t stream) {
    if (!x || !w || !y || (uintptr_t(x) | uintptr_t(w)) % 16 ||
        m <= 0 || n <= 0 || k <= 0 || m % 64 || n % 64 || k % 64 ||
        int64_t(m) * n > INT32_MAX || int64_t(n) * k > INT32_MAX ||
        int64_t(m) * k > INT32_MAX || m / (std::is_same_v<T, hip_bfloat16> ? BF16_ROWS : 64) > 65535)
        return hipErrorInvalidValue;
    project<false, false>(x, w, y, m, n, k, stream, bias);
    return hipGetLastError();
}

// Inputs in forward layout: X[M,K], W[N,K], dY[M,N]. A null output skips
// that gradient entirely (e.g. the first layer typically needs only dW).
template<typename T>
int train_backward(const Pack* x, const Pack* w, const Pack* dy, T* dx, T* dw,
                   int m, int n, int k, hipStream_t stream) {
    constexpr int rows = std::is_same_v<T, hip_bfloat16> ? BF16_ROWS : 64;
    if (!x || !w || !dy || (uintptr_t(x) | uintptr_t(w) | uintptr_t(dy)) % 16 ||
        m <= 0 || n <= 0 || k <= 0 || m % 64 || n % 64 || k % 64 ||
        int64_t(m) * n > INT32_MAX || int64_t(n) * k > INT32_MAX ||
        int64_t(m) * k > INT32_MAX || m / rows > 65535 || n / rows > 65535)
        return hipErrorInvalidValue;
    if (dx) {
        // dX = dY @ W, reducing over N.
        project<false, true>(dy, w, dx, m, k, n, stream);
        const auto status = hipGetLastError();
        if (status != hipSuccess) return status;
    }
    if (dw) {
        // dW = dY.T @ X, reducing over M.
        project<true, true>(dy, x, dw, n, k, m, stream);
        return hipGetLastError();
    }
    return hipSuccess;
}

} // namespace

extern "C" int bf16_train_forward(const Pack* x, const Pack* w, const hip_bfloat16* bias,
                                  hip_bfloat16* y, int m, int n, int k, hipStream_t stream) {
    return train_forward(x, w, bias, y, m, n, k, stream);
}

extern "C" int bf16_backward(const Pack* x, const Pack* w, const Pack* dy,
                             hip_bfloat16* dx, hip_bfloat16* dw, int m, int n, int k,
                             hipStream_t stream) {
    return train_backward(x, w, dy, dx, dw, m, n, k, stream);
}

extern "C" int fp16_linear(const Pack* x, const Pack* w, const _Float16* bias,
                           _Float16* y, int m, int n, int k, hipStream_t stream) {
    return train_forward(x, w, bias, y, m, n, k, stream);
}

extern "C" int fp16_backward(const Pack* x, const Pack* w, const Pack* dy,
                             _Float16* dx, _Float16* dw, int m, int n, int k,
                             hipStream_t stream) {
    return train_backward(x, w, dy, dx, dw, m, n, k, stream);
}

// Non-overlapping contiguous device buffers, current HIP device and caller's stream.
extern "C" int bf16_linear(const Pack* x, const Pack* w, hip_bfloat16* y,
                           int m, int n, int k, int variant, hipStream_t stream) {
    if (!x || !w || !y || (uintptr_t(x) | uintptr_t(w)) % 16 ||
        m <= 0 || (m != 1 && m % 8) || n <= 0 || k <= 0 || k % 8 ||
        int64_t(m) * n > INT32_MAX || int64_t(n) * k > INT32_MAX ||
        int64_t(m) * k > INT32_MAX || m > 65535 * 8)
        return hipErrorInvalidValue;
    if (variant == 32 || variant == 64) {
        if (m % variant || n % 64 || k % 32) return hipErrorInvalidValue;
        const dim3 grid(n / 64, m / variant);
        if (variant == 32)
            linear_tile<32, false, false, hip_bfloat16><<<grid, 128, 0, stream>>>(x, w, y, n, k / 8, nullptr);
        else
            linear_tile<64, false, false, hip_bfloat16><<<grid, 256, 0, stream>>>(x, w, y, n, k / 8, nullptr);
        return hipGetLastError();
    }
    const int cols = variant;
    if ((cols != 1 && cols != 2 && cols != 4) || n % cols) return hipErrorInvalidValue;
    if (m == 1) {
        if (cols == 1) launch<1, 1>(x, w, y, m, n, k, stream);
        if (cols == 2) launch<1, 2>(x, w, y, m, n, k, stream);
        if (cols == 4) launch<1, 4>(x, w, y, m, n, k, stream);
    } else {
        if (cols == 1) launch<8, 1>(x, w, y, m, n, k, stream);
        if (cols == 2) launch<8, 2>(x, w, y, m, n, k, stream);
        if (cols == 4) launch<8, 4>(x, w, y, m, n, k, stream);
    }
    return hipGetLastError();
}
