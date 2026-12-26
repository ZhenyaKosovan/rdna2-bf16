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
// a block of Rows x 64 outputs. Each lane accumulates a RegRows x RegCols patch in FP32.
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

template<int Rows, int RegRows, int RegCols, int Cols = 64>
struct TileGeometry {
    static_assert(Rows == 32 || Rows == 64 || Rows == 128);
    static_assert(Cols == 64 || Cols == 128);
    static_assert(RegRows == 4 || RegRows == 8);
    static_assert(RegCols == 4 || RegCols == 8);
    static constexpr int cols = Cols;
    static constexpr int threads_x = cols / RegCols;
    static constexpr int threads_y = Rows / RegRows;
    static constexpr int block_threads = threads_x * threads_y;
    // A group of 4 threads stages 32 halves. Every pass loads span rows.
    static constexpr int span = block_threads / 4;
    static_assert(Rows % RegRows == 0);
    static_assert(cols % RegCols == 0);
    static_assert(block_threads % wave == 0);
    static_assert(span % 4 == 0);
    static_assert(Rows % span == 0);
    static_assert(cols % span == 0);
    static constexpr int xloads = Rows / span;
    static constexpr int wloads = cols / span;
};

template<bool LdsFp32, int Rows, int Cols, int TileK>
struct LdsStorage {
    unsigned xs[TileK / 2][Rows + 4];
    unsigned ws[TileK / 2][Cols + 4];
};

template<int Rows, int Cols, int TileK>
struct LdsStorage<true, Rows, Cols, TileK> {
    float xs[TileK][Rows + 4];
    float ws[TileK][Cols + 4];
};

template<bool Transposed, int Span, int Pitch>
__device__ __forceinline__ void stage_pack_fp32(float (*dst)[Pitch], int offset, Pack p) {
    const int tid = threadIdx.x;
    if constexpr (!Transposed) {
        const int row = offset + tid / 4;
        const int kbase = 8 * (tid % 4);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            dst[kbase + 2 * t][row] = __uint_as_float(p.word[t] << 16);
            dst[kbase + 2 * t + 1][row] = __uint_as_float(p.word[t] & 0xffff0000u);
        }
    } else {
        // Transposed loads deliver 4 contiguous output columns for an even
        // reduction row (word[0..1]) and the adjacent odd row (word[2..3]).
        constexpr int lanes = Span / 4;
        const int rbase = 2 * (tid / lanes);
        const int col = offset + 4 * (tid % lanes);
        const float4 even_v = make_float4(
            __uint_as_float(p.word[0] << 16),
            __uint_as_float(p.word[0] & 0xffff0000u),
            __uint_as_float(p.word[1] << 16),
            __uint_as_float(p.word[1] & 0xffff0000u));
        const float4 odd_v = make_float4(
            __uint_as_float(p.word[2] << 16),
            __uint_as_float(p.word[2] & 0xffff0000u),
            __uint_as_float(p.word[3] << 16),
            __uint_as_float(p.word[3] & 0xffff0000u));
        *reinterpret_cast<float4*>(&dst[rbase][col]) = even_v;
        *reinterpret_cast<float4*>(&dst[rbase + 1][col]) = odd_v;
    }
}

template<int RegRows, int RegCols>
struct Fragment {
    unsigned ax[RegRows];
    unsigned bw[RegCols];
};

template<int RegRows, int RegCols>
struct FragmentFp32 {
    float ax[RegRows];
    float bw[RegCols];
};

template<int RegRows, int RegCols, int XPitch, int WPitch>
__device__ __forceinline__ Fragment<RegRows, RegCols> read_fragment(
    const unsigned (&xs)[16][XPitch], const unsigned (&ws)[16][WPitch],
    int t, int i0, int j0) {
    Fragment<RegRows, RegCols> f;
#pragma unroll
    for (int i = 0; i < RegRows; ++i) f.ax[i] = xs[t][i0 + i];
#pragma unroll
    for (int j = 0; j < RegCols; ++j) f.bw[j] = ws[t][j0 + j];
    return f;
}

template<int RegRows, int RegCols, int XPitch, int WPitch>
__device__ __forceinline__ FragmentFp32<RegRows, RegCols> read_fragment_fp32(
    const float (&xs)[32][XPitch], const float (&ws)[32][WPitch],
    int k, int i0, int j0) {
    FragmentFp32<RegRows, RegCols> f;
#pragma unroll
    for (int i = 0; i < RegRows; ++i) f.ax[i] = xs[k][i0 + i];
#pragma unroll
    for (int j = 0; j < RegCols; ++j) f.bw[j] = ws[k][j0 + j];
    return f;
}

template<int RegRows, int RegCols>
__device__ __forceinline__ void accumulate_fragment_fp32(
    const FragmentFp32<RegRows, RegCols>& f, float (&acc)[RegRows][RegCols]) {
#pragma unroll
    for (int i = 0; i < RegRows; ++i) {
        const float u = f.ax[i];
#pragma unroll
        for (int j = 0; j < RegCols; ++j)
            acc[i][j] = fmaf(u, f.bw[j], acc[i][j]);
    }
}

template<typename T, int RegRows, int RegCols>
__device__ __forceinline__ void accumulate_fragment(
    const Fragment<RegRows, RegCols>& f, float (&acc)[RegRows][RegCols]) {
    if constexpr (std::is_same_v<T, _Float16>) {
        // RDNA 2: two native FP16 products per FP32 accumulator update.
#pragma unroll
        for (int i = 0; i < RegRows; ++i) {
            const auto u = __builtin_bit_cast(HalfPair, f.ax[i]);
#pragma unroll
            for (int j = 0; j < RegCols; ++j) {
                const auto v = __builtin_bit_cast(HalfPair, f.bw[j]);
                acc[i][j] = __builtin_amdgcn_fdot2(u, v, acc[i][j], false);
            }
        }
    } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < RegRows; ++i) {
                const float u = __uint_as_float(h ? f.ax[i] & 0xffff0000u : f.ax[i] << 16);
#pragma unroll
                for (int j = 0; j < RegCols; ++j) {
                    const float v = __uint_as_float(h ? f.bw[j] & 0xffff0000u : f.bw[j] << 16);
                    acc[i][j] = fmaf(u, v, acc[i][j]);
                }
            }
        }
    }
}

#ifndef BF16_MIN_WAVES_PER_EU
#define BF16_MIN_WAVES_PER_EU 0
#endif

template<int Rows, bool TransX, bool TransW, typename T,
         int RegRows = 4, int RegCols = 4, int Unroll = 4, bool LdsPrefetch = false,
         bool VecEpi = false, bool LdsFp32 = false, int Cols = 64>
__device__ __forceinline__ void linear_tile_body(
    const Pack* __restrict__ x, const Pack* __restrict__ w,
    T* __restrict__ y, int n, int stride, const T* bias) {
    constexpr int tile_k = 32;
    static_assert(Unroll == 4 || Unroll == 8);
    static_assert(!LdsFp32 || std::is_same_v<T, hip_bfloat16>);
    using G = TileGeometry<Rows, RegRows, RegCols, Cols>;
    __shared__ LdsStorage<LdsFp32, Rows, G::cols, tile_k> lds;
    const int tid = threadIdx.x;
    const int top = blockIdx.y * Rows, left = blockIdx.x * G::cols;
    const int i0 = tid / G::threads_x * RegRows, j0 = tid % G::threads_x * RegCols;
    const int m = gridDim.y * Rows;
    Pack a[G::xloads], b[G::wloads];
#pragma unroll
    for (int l = 0; l < G::xloads; ++l)
        a[l] = load_pack<TransX, G::span>(x, top + l * G::span, m, stride, 0);
#pragma unroll
    for (int l = 0; l < G::wloads; ++l)
        b[l] = load_pack<TransW, G::span>(w, left + l * G::span, n, stride, 0);
    float acc[RegRows][RegCols] = {};
    for (int base = 0; base < stride; base += 4) {
        if constexpr (LdsFp32) {
#pragma unroll
            for (int l = 0; l < G::xloads; ++l) stage_pack_fp32<TransX, G::span>(lds.xs, l * G::span, a[l]);
#pragma unroll
            for (int l = 0; l < G::wloads; ++l) stage_pack_fp32<TransW, G::span>(lds.ws, l * G::span, b[l]);
        } else {
#pragma unroll
            for (int l = 0; l < G::xloads; ++l) stage_pack<TransX, G::span>(lds.xs, l * G::span, a[l]);
#pragma unroll
            for (int l = 0; l < G::wloads; ++l) stage_pack<TransW, G::span>(lds.ws, l * G::span, b[l]);
        }
        __syncthreads();
        // Have the next global loads in flight during this tile's arithmetic.
        if (base + 4 < stride) {
#pragma unroll
            for (int l = 0; l < G::xloads; ++l)
                a[l] = load_pack<TransX, G::span>(x, top + l * G::span, m, stride, base + 4);
#pragma unroll
            for (int l = 0; l < G::wloads; ++l)
                b[l] = load_pack<TransW, G::span>(w, left + l * G::span, n, stride, base + 4);
        }
        if constexpr (LdsFp32) {
#pragma clang loop unroll_count(Unroll * 2)
            for (int k = 0; k < tile_k; ++k) {
                auto cur = read_fragment_fp32<RegRows, RegCols>(lds.xs, lds.ws, k, i0, j0);
                accumulate_fragment_fp32(cur, acc);
            }
        } else if constexpr (LdsPrefetch) {
            auto cur = read_fragment<RegRows, RegCols>(lds.xs, lds.ws, 0, i0, j0);
#pragma clang loop unroll_count(Unroll)
            for (int t = 0; t < tile_k / 2 - 1; ++t) {
                auto next = read_fragment<RegRows, RegCols>(lds.xs, lds.ws, t + 1, i0, j0);
                accumulate_fragment<T>(cur, acc);
                cur = next;
            }
            accumulate_fragment<T>(cur, acc);
        } else {
#pragma clang loop unroll_count(Unroll)
            for (int t = 0; t < tile_k / 2; ++t) {
                auto cur = read_fragment<RegRows, RegCols>(lds.xs, lds.ws, t, i0, j0);
                accumulate_fragment<T>(cur, acc);
            }
        }
        __syncthreads();
    }
    if constexpr (VecEpi && std::is_same_v<T, hip_bfloat16> && RegCols == 8) {
        if constexpr (!TransX && !TransW) {
            if (bias) {
                float bv[8];
                unpack(*reinterpret_cast<const Pack*>(bias + left + j0), bv);
#pragma unroll
                for (int i = 0; i < RegRows; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] += bv[j];
            }
        }
#pragma unroll
        for (int i = 0; i < RegRows; ++i) {
            Pack out_pack;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint16_t b0 = __builtin_bit_cast(uint16_t, hip_bfloat16(acc[i][2 * p]));
                const uint16_t b1 = __builtin_bit_cast(uint16_t, hip_bfloat16(acc[i][2 * p + 1]));
                out_pack.word[p] = static_cast<unsigned>(b0) | (static_cast<unsigned>(b1) << 16);
            }
            *reinterpret_cast<Pack*>(y + (top + i0 + i) * n + left + j0) = out_pack;
        }
    } else {
#pragma unroll
        for (int i = 0; i < RegRows; ++i)
#pragma unroll
            for (int j = 0; j < RegCols; ++j) {
                const int col = left + j0 + j;
                float value = acc[i][j];
                if (bias) value += float(bias[col]);
                y[(top + i0 + i) * n + col] = T(value);
            }
    }
}

template<int Rows, bool TransX, bool TransW, typename T,
         int RegRows = 4, int RegCols = 4, int Unroll = 4, bool LdsPrefetch = false,
         bool VecEpi = false, bool LdsFp32 = false, int Cols = 64>
__global__ __launch_bounds__((TileGeometry<Rows, RegRows, RegCols, Cols>::block_threads))
void linear_tile(
    const Pack* __restrict__ x, const Pack* __restrict__ w,
    T* __restrict__ y, int n, int stride, const T* bias) {
    linear_tile_body<Rows, TransX, TransW, T, RegRows, RegCols, Unroll, LdsPrefetch, VecEpi, LdsFp32, Cols>(
        x, w, y, n, stride, bias);
}

#if BF16_MIN_WAVES_PER_EU > 0
template<int Rows, bool TransX, bool TransW, typename T,
         int RegRows = 4, int RegCols = 4, int Unroll = 4, bool LdsPrefetch = false,
         bool VecEpi = false, bool LdsFp32 = false, int Cols = 64>
__global__ __launch_bounds__((TileGeometry<Rows, RegRows, RegCols, Cols>::block_threads), BF16_MIN_WAVES_PER_EU)
void linear_tile_occ(
    const Pack* __restrict__ x, const Pack* __restrict__ w,
    T* __restrict__ y, int n, int stride, const T* bias) {
    linear_tile_body<Rows, TransX, TransW, T, RegRows, RegCols, Unroll, LdsPrefetch, VecEpi, LdsFp32, Cols>(
        x, w, y, n, stride, bias);
}
#endif

// Compile-time knobs for isolated benchmark builds. Defaults match the control.
#ifndef BF16_ROWS
#define BF16_ROWS 64
#endif
#ifndef BF16_COLS
#define BF16_COLS 64
#endif
#ifndef BF16_REG_ROWS
#define BF16_REG_ROWS 4
#endif
#ifndef BF16_REG_COLS
#define BF16_REG_COLS 4
#endif
#ifndef BF16_UNROLL
#define BF16_UNROLL 4
#endif
#ifndef BF16_LDS_PREFETCH
#define BF16_LDS_PREFETCH 0
#endif
#ifndef BF16_VEC_EPILOGUE
#define BF16_VEC_EPILOGUE 0
#endif
#ifndef BF16_LDS_FP32
#define BF16_LDS_FP32 0
#endif
#ifndef BF16_MIN_WGS_128
#define BF16_MIN_WGS_128 14
#endif
static_assert(BF16_COLS == 64 || BF16_COLS == 128);
static_assert(BF16_LDS_PREFETCH == 0 || BF16_LDS_PREFETCH == 1);
static_assert(BF16_VEC_EPILOGUE == 0 || BF16_VEC_EPILOGUE == 1);
static_assert(BF16_LDS_FP32 == 0 || BF16_LDS_FP32 == 1);

template<bool TransX, bool TransW, typename T>
void project(const Pack* a, const Pack* b, T* out, int m, int n, int k,
             hipStream_t stream, const T* bias = nullptr) {
    constexpr bool bf = std::is_same_v<T, hip_bfloat16>;
    constexpr int rows = bf ? BF16_ROWS : 64;
    constexpr int cols = bf ? BF16_COLS : 64;
    constexpr int reg_rows = bf ? BF16_REG_ROWS : 4;
    constexpr int reg_cols = bf ? BF16_REG_COLS : 4;
    constexpr int unroll = bf ? BF16_UNROLL : 4;
    constexpr bool prefetch = bf && (BF16_LDS_PREFETCH != 0);
    constexpr bool vec_epi = bf && (BF16_VEC_EPILOGUE != 0);
    constexpr bool lds_fp32 = bf && (BF16_LDS_FP32 != 0);
    if constexpr (bf && rows == 128 && cols == 128) {
        if (m % 128 == 0 && n % 128 == 0 && (m / 128) * (n / 128) >= BF16_MIN_WGS_128) {
            using G128 = TileGeometry<128, reg_rows, reg_cols, 128>;
            const dim3 grid(n / 128, m / 128);
            linear_tile<128, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, 128>
                <<<grid, G128::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
            return;
        }
        if (m % 128 == 0 && (m / 128) * (n / 64) >= BF16_MIN_WGS_128) {
            using G128x64 = TileGeometry<128, reg_rows, reg_cols, 64>;
            const dim3 grid(n / 64, m / 128);
            linear_tile<128, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, 64>
                <<<grid, G128x64::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
            return;
        }
        using G64 = TileGeometry<64, reg_rows, reg_cols, 64>;
        const dim3 grid(n / 64, m / 64);
        linear_tile<64, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, 64>
            <<<grid, G64::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
        return;
    } else if constexpr (bf && rows == 128) {
        if (m % 128 == 0 && (m / 128) * (n / 64) >= BF16_MIN_WGS_128) {
            using G128 = TileGeometry<128, reg_rows, reg_cols, 64>;
            const dim3 grid(n / 64, m / 128);
#if BF16_MIN_WAVES_PER_EU > 0
            linear_tile_occ<128, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, 64>
                <<<grid, G128::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
#else
            linear_tile<128, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, 64>
                <<<grid, G128::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
#endif
            return;
        }
        using G64 = TileGeometry<64, reg_rows, reg_cols, 64>;
        const dim3 grid(n / 64, m / 64);
        linear_tile<64, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, 64>
            <<<grid, G64::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
        return;
    } else if constexpr (bf && cols == 128) {
        if (n % 128 == 0 && (m / 64) * (n / 128) >= BF16_MIN_WGS_128) {
            using G64x128 = TileGeometry<64, reg_rows, reg_cols, 128>;
            const dim3 grid(n / 128, m / 64);
            linear_tile<64, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, 128>
                <<<grid, G64x128::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
            return;
        }
        using G64 = TileGeometry<64, reg_rows, reg_cols, 64>;
        const dim3 grid(n / 64, m / 64);
        linear_tile<64, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, 64>
            <<<grid, G64::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
        return;
    } else {
        using G = TileGeometry<rows, reg_rows, reg_cols, cols>;
        const dim3 grid(n / cols, m / rows);
        linear_tile<rows, TransX, TransW, T, reg_rows, reg_cols, unroll, prefetch, vec_epi, lds_fp32, cols>
            <<<grid, G::block_threads, 0, stream>>>(a, b, out, n, k / 8, bias);
    }
}

// One launch path for training. T determines the packed representation, math,
// bias conversion and final rounding; layouts and stream handling are shared.
template<typename T>
int train_forward(const Pack* x, const Pack* w, const T* bias,
                  T* y, int m, int n, int k, hipStream_t stream) {
    constexpr int min_rows = (std::is_same_v<T, hip_bfloat16> && BF16_ROWS < 64) ? BF16_ROWS : 64;
    if (!x || !w || !y || (uintptr_t(x) | uintptr_t(w) | uintptr_t(y) | (bias ? uintptr_t(bias) : 0)) % 16 ||
        m <= 0 || n <= 0 || k <= 0 || m % 64 || n % 64 || k % 64 ||
        int64_t(m) * n > INT32_MAX || int64_t(n) * k > INT32_MAX ||
        int64_t(m) * k > INT32_MAX || m / min_rows > 65535)
        return hipErrorInvalidValue;
    project<false, false>(x, w, y, m, n, k, stream, bias);
    return hipGetLastError();
}

// Inputs in forward layout: X[M,K], W[N,K], dY[M,N]. A null output skips
// that gradient entirely (e.g. the first layer typically needs only dW).
template<typename T>
int train_backward(const Pack* x, const Pack* w, const Pack* dy, T* dx, T* dw,
                   int m, int n, int k, hipStream_t stream) {
    constexpr int min_rows = (std::is_same_v<T, hip_bfloat16> && BF16_ROWS < 64) ? BF16_ROWS : 64;
    if (!x || !w || !dy ||
        (uintptr_t(x) | uintptr_t(w) | uintptr_t(dy) | (dx ? uintptr_t(dx) : 0) | (dw ? uintptr_t(dw) : 0)) % 16 ||
        m <= 0 || n <= 0 || k <= 0 || m % 64 || n % 64 || k % 64 ||
        int64_t(m) * n > INT32_MAX || int64_t(n) * k > INT32_MAX ||
        int64_t(m) * k > INT32_MAX || m / min_rows > 65535 || n / min_rows > 65535)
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
