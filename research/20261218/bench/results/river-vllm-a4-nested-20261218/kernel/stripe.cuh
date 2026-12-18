// Ampere BF16 and symmetric GPTQ W4/G128. A single grid interleaves the
// two types of output tiles. Each warp accumulates a separate K stripe.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

using U = unsigned;
using V = uint4;

__device__ __forceinline__ void mma(float4 &d, V a, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// A uint contains two signed (offset 8) nibbles at bit positions 0 and 16.
// 128..143 are exactly representable in BF16, so subtracting 136 is exact.
__device__ __forceinline__ U unpack(U q, U scale) {
    U x = (q & 0x000f000fU) | 0x43004300U;
    U y;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(y) : "r"(x), "r"(0x3f803f80U), "r"(0xc308c308U));
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(y) : "r"(y), "r"(scale), "r"(0U));
    return y;
}

// Keep the same two BF16 roundings as vLLM's packed silu_and_mul.
// The two half-vectors occupy adjacent K-element spans of the same row.
__device__ __forceinline__ U silu_mul(U gate, U up) {
    float a = __uint_as_float(gate << 16);
    float b = __uint_as_float(gate & 0xffff0000U);
    a = a / (1.f + expf(-a));
    b = b / (1.f + expf(-b));
    U act;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(act) : "f"(b), "f"(a));
    U y;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(y) : "r"(act), "r"(up), "r"(0U));
    return y;
}

// Each warp gathers a 16x16 tile directly in mma.sync fragment order.
template <bool Gated>
__global__ void pack_x(const U *__restrict__ x, const int *rows, V *packed, int k16, int m) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int group = warp / k16;
    int lane = threadIdx.x % 32;
    int r = group * 16 + lane / 4;
    int a = min(m-1, max(0, rows[r]));
    int b = min(m-1, max(0, rows[r + 8]));
    int col = (warp % k16) * 8 + lane % 4;
    int half = k16 * 8;
    int stride = Gated ? 2 * half : half;
    int p = a * stride + col, q = b * stride + col;
    V tile = make_uint4(x[p], x[q], x[p+4], x[q+4]);
    if constexpr (Gated) {
        tile = make_uint4(silu_mul(tile.x, x[p+half]), silu_mul(tile.y, x[q+half]),
                          silu_mul(tile.z, x[p+half+4]), silu_mul(tile.w, x[q+half+4]));
    }
    packed[warp * 32 + lane] = tile;
}

__device__ __forceinline__ U pair(float a, float b) {
    U result;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(result) : "f"(b), "f"(a));
    return result;
}

__device__ __forceinline__ U word(V v, int u) {
    return u == 0 ? v.x : u == 1 ? v.y : u == 2 ? v.z : v.w;
}

template <bool Low, int M, int Warps, int Width=1, bool Compact=false>
__device__ __forceinline__ void product(const V *a, const V *weights,
        const U *scales, const int *rows, U *out, int m, int n, int k16, int col, float4 *sm, int extras = 0) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float4 acc[M][2*Width] = {};
    const V *w = Compact ? nullptr : weights + col * (k16 / (Low ? 4 : 1)) * 32 + lane;
    // Four consecutive column tiles reuse the same activation fragment.
    // M=2 additionally shares each decoded weight across two row tiles.
    if constexpr (Low && Width == 4) {
        for (int i = warp * 4; i < k16; i += 4 * Warps) {
            V packed[Width];
            #pragma unroll
            for (int u=0;u<Width;u++)
                packed[u]=__ldcg(w+(u*k16/4+i/4)*32);
            // Four adjacent column tiles share one vectorized scale read.
            int so = (i / 8) * (n / 2) + (col / 4) * 32 + (lane / 4) * 4;
            V s = *reinterpret_cast<const V*>(scales + so);
            U scale[4] = {s.x, s.y, s.z, s.w};
            #pragma unroll
            for (int j=0;j<4;j++) {
                V xs[M];
                #pragma unroll
                for (int t=0;t<M;t++) xs[t]=a[(t*k16+i+j)*32+lane];
                #pragma unroll
                for (int u=0;u<Width;u++) {
                    V z=packed[u];
                    U v=j==0 ? z.x : (j==1 ? z.y : (j==2 ? z.z : z.w));
                    U s0=(scale[u]&65535U)*65537U, s1=(scale[u]>>16)*65537U;
                    U b0=unpack(v,s0),b1=unpack(v>>4,s0);
                    U b2=unpack(v>>8,s1),b3=unpack(v>>12,s1);
                    #pragma unroll
                    for (int t=0;t<M;t++) {
                        mma(acc[t][2*u],xs[t],b0,b1);
                        mma(acc[t][2*u+1],xs[t],b2,b3);
                    }
                }
            }
        }
    } else if constexpr (Low) {
        // Four consecutive k16 fragments per 128-bit load, two per scale.
        for (int i = warp * 4; i < k16; i += 4 * Warps) {
            #pragma unroll
            for (int u = 0; u < Width; u++) {
                V packed = __ldcg(w + (u*k16/4 + i / 4) * 32);
                U s = scales[(i / 8) * (n / 2) + ((col+u) / 4) * 32 + (lane / 4) * 4 + (col+u) % 4];
                U s0 = (s & 65535U) * 65537U, s1 = (s >> 16) * 65537U;
                U values[4] = {packed.x, packed.y, packed.z, packed.w};
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    U v = values[j];
                    U b0 = unpack(v, s0), b1 = unpack(v >> 4, s0);
                    U b2 = unpack(v >> 8, s1), b3 = unpack(v >> 12, s1);
                    #pragma unroll
                    for (int t = 0; t < M; t++) {
                        V x = a[(t * k16 + i + j) * 32 + lane];
                        mma(acc[t][2*u], x, b0, b1);
                        mma(acc[t][2*u+1], x, b2, b3);
                    }
                }
            }
        }
    } else if constexpr (Compact) {
        // One warp reads a 64x16 packet. Its three fixed planes come first.
        // Only packets containing outliers have an extra (raw) fourth plane.
        static_assert(Width == 4);
        constexpr U mask = 0x87ff87ffU, bias = 0x36803680U;
        const U *header = reinterpret_cast<const U*>(weights);
        const int total = n / 64 * k16;
        const V *body = reinterpret_cast<const V*>(header + total);
        #pragma unroll 4
        for (int i = warp; i < k16; i += Warps) {
            int tile = (col / 4) * k16 + i;
            const V *p = body + tile * 96 + lane;
            V first = __ldcg(p), second = __ldcg(p + 32), third = __ldcg(p + 64);
            U extra = header[tile];
            V fourth = {};
            if (extra && extra <= unsigned(extras))
                fourth = __ldcg(body + total * 96 + (extra - 1) * 32 + lane);
            #pragma unroll
            for (int u = 0; u < Width; u++) {
                U b0 = word(first, u), b1 = word(second, u), b2 = word(third, u);
                U b3 = word(fourth, u);
                if (!extra) {
                    b3 = (((b0 >> 11) & 0x000f000fU) | ((b1 >> 7) & 0x00f000f0U)
                         | ((b2 >> 3) & 0x07000700U) | ((b2 << 1) & 0x80008000U)) + bias;
                    b0 = (b0 & mask) + bias;
                    b1 = (b1 & mask) + bias;
                    b2 = (b2 & mask) + bias;
                }
                #pragma unroll
                for (int t = 0; t < M; t++) {
                    V x = a[(t * k16 + i) * 32 + lane];
                    mma(acc[t][2*u], x, b0, b1);
                    mma(acc[t][2*u+1], x, b2, b3);
                }
            }
        }
    } else {
        #pragma unroll 4
        for (int i = warp; i < k16; i += Warps) {
            V act[M];
            #pragma unroll
            for (int p=0; p<M; ++p)
                act[p] = a[(p*k16+i)*32+lane];
            #pragma unroll
            for (int u=0; u<Width; ++u) {
                V b = __ldcg(weights + ((col/16*k16+i)*16+(col%16)+u)*32+lane);
                #pragma unroll
                for (int p=0; p<M; ++p) {
                    mma(acc[p][2*u], act[p], b.x, b.y);
                    mma(acc[p][2*u+1], act[p], b.z, b.w);
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M * 2 * Width; j++) {
        if (warp != 0)
            sm[(j * (Warps-1) + warp-1) * 32 + lane] = acc[j/(2*Width)][j%(2*Width)];
    }
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int j = 0; j < M * 2 * Width; j++) {
        float4 sum = acc[j/(2*Width)][j%(2*Width)];
        #pragma unroll
        for (int z = 0; z < Warps-1; z++) {
            float4 p = sm[(j * (Warps-1) + z) * 32 + lane];
            sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
        }
        int i = 16 * (j / (2*Width)) + lane / 4;
        int c = col * 8 + (j % (2*Width)) * 4 + lane % 4;
        int r0 = rows[i], r1 = rows[i+8];
        if (unsigned(r0) < unsigned(m)) out[r0 * (n / 2) + c] = pair(sum.x, sum.y);
        if (unsigned(r1) < unsigned(m)) out[r1 * (n / 2) + c] = pair(sum.z, sum.w);
    }
}

// Include one spare 16-row panel for the alignment gap between groups.
// Both paths reuse a row tile across Width adjacent column tiles. The
// W4 path also reuses each dequantized weight across LowM panels.
template <int LowM, int Warps, int Width, bool Tail, bool Compact=false>
__global__ void mixed(const V *x, const V *high, const V *low, const U *scales,
                      const int *rows, const int *counts, U *out, int m, int k16, int n, int extras) {
    __shared__ float4 sm[LowM * Width * 2 * (Warps-1) * 32];
    int groups = (m+15)/16 + 1;
    if constexpr (Tail) {
        int t = blockIdx.x % 4;
        int col = (blockIdx.x / 4) * Width;
        product<true,1,Warps,Width>(x + t*k16*32, low, scales, rows + t*16,
                                    out, m, n, k16, col, sm);
    } else {
        int hi = (min(m, max(0, counts[0])) + 15) / 16;
        int lo = (min(m, max(0, counts[1])) + 16 * LowM - 1) / (16 * LowM);
        int g = blockIdx.x % groups;
        int col = blockIdx.x / groups * Width;
        if (g >= hi + lo) return;
        if (g < hi) {
            if constexpr (Compact && LowM == 2) {
                // One CTA owns two adjacent high panels when both are live.
                if (g & 1) return;
                if (g + 1 < hi) {
                    product<false,2,Warps,Width,true>(x + g*k16*32, high, scales, rows + g*16,
                                                     out, m, n, k16, col, sm, extras);
                    return;
                }
            }
            product<false,1,Warps,Width,Compact>(x + g*k16*32, high, scales, rows + g*16,
                                                out, m, n, k16, col, sm, extras);
        } else {
            int t = hi + (g - hi) * LowM;
            if (t >= groups) return;
            product<true,LowM,Warps,Width>(x + t*k16*32, low, scales, rows + t*16,
                                           out, m, n, k16, col, sm);
        }
    }
}

} // namespace

void launch(cudaStream_t stream, const void *x, const void *high, const void *low,
            const void *scales, const int *rows, const int *counts, void *packed,
            void *out, int m, int k, int n, int low_m, int warps, int width, bool tail, bool gated, int extras) {
    int groups = (m+15)/16 + 1;
    int panels = tail ? 4 : groups + low_m - 1;
    int pack_blocks = panels * (k/16) / 4;
    if (gated)
        pack_x<true><<<pack_blocks,128,0,stream>>>((const U*)x, rows, (V*)packed, k/16, m);
    else
        pack_x<false><<<pack_blocks,128,0,stream>>>((const U*)x, rows, (V*)packed, k/16, m);
    int blocks = (n/16/width) * (tail ? 4 : groups);
    #define RUN(L,W,N,T,C) mixed<L,W,N,T,C><<<blocks,32*W,0,stream>>>( \
        (const V*)packed, (const V*)high, (const V*)low, (const U*)scales, rows, counts, \
        (U*)out, m, k/16, n, extras)
    #define DISPATCH(L,W,N,T) RUN(L,W,N,T,false)
    #define CALL(L,W,N) if (low_m == L && warps == W && width == N)
    if (extras >= 0) {
        CALL(2,4,4) RUN(2,4,4,false,true);
        CALL(1,2,4) RUN(1,2,4,false,true);
    } else if (tail) {
        CALL(1,4,4) DISPATCH(1,4,4,true);
        CALL(1,4,2) DISPATCH(1,4,2,true);
        CALL(1,8,2) DISPATCH(1,8,2,true);
        CALL(1,4,1) DISPATCH(1,4,1,true);
        CALL(1,8,1) DISPATCH(1,8,1,true);
    } else {
        CALL(2,4,4) DISPATCH(2,4,4,false);
        CALL(1,2,1) DISPATCH(1,2,1,false);
        CALL(1,4,1) DISPATCH(1,4,1,false);
        CALL(1,8,1) DISPATCH(1,8,1,false);
        CALL(2,8,1) DISPATCH(2,8,1,false);
        CALL(2,4,1) DISPATCH(2,4,1,false);
        CALL(1,2,2) DISPATCH(1,2,2,false);
        CALL(1,4,2) DISPATCH(1,4,2,false);
        CALL(1,2,4) DISPATCH(1,2,4,false);
        CALL(1,4,4) DISPATCH(1,4,4,false);
    }
}
