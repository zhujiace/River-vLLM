// Ampere BF16 and symmetric GPTQ W4/G128. A single grid interleaves the
// two types of output tiles. Each warp accumulates a separate K stripe.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cub/block/block_reduce.cuh>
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
__device__ __forceinline__ U pair(float a, float b) {
    U result;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(result) : "f"(b), "f"(a));
    return result;
}

__device__ __forceinline__ U word(V v, int u) {
    return u == 0 ? v.x : u == 1 ? v.y : u == 2 ? v.z : v.w;
}

template <int M, int Warps, int Width>
__device__ __forceinline__ void product(const V *a, const V *weights,
        const int *rows, U *out, int m, int n, int k16, int col, float4 *sm) {
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    float4 acc[M][2*Width]={};
    {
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
using H=__nv_bfloat16;

template<int Group=32>
__device__ __forceinline__ void encode_vector(V v, U &first, U &second, float &s) {
    float vals[8],lo=0,hi=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        vals[i]=__uint_as_float((i&1)?(word(v,i/2)&0xffff0000U):(word(v,i/2)<<16));
        lo=fminf(lo,vals[i]); hi=fmaxf(hi,vals[i]);
    }
    #pragma unroll
    for(int i=1;i<Group/8;i*=2){
        lo=fminf(lo,__shfl_xor_sync(0xffffffff,lo,i));
        hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,i));
    }
    s=fmaxf(__fdiv_rn(hi-lo,15.f),1e-12f);
    int z=__float2int_rd(__fdiv_rn(-lo,s)+0.5f);
    // For affine u-z, split the two signed IMMA operands as
    // (u-8)+(8-z). For z=0, (7-u)-7 and -s avoid a signed +8.
    // PTX packs the two low nibbles and shifts prior pairs up by 8.
    U packed=0;
    #pragma unroll
    for(int i=7;i>0;i-=2){
        int a=__float2int_rd(__fdiv_rn(vals[i],s)+0.5f)+z;
        int b=__float2int_rd(__fdiv_rn(vals[i-1],s)+0.5f)+z;
        asm("cvt.pack.sat.u4.s32.b32 %0,%1,%2,%3;"
            : "=r"(packed) : "r"(a),"r"(b),"r"(packed));
    }
    first=packed^(z?0x88888888u:0x77777777u);
    second=((z?8-z:-7)&15)*0x11111111u;
    if(!z)s=-s;
}

template<bool Gated>
__device__ __forceinline__ void encode(const U *x,int row,int col,int k,U &first,U &second,float &s){
    int offset = row*(Gated?k:k/2)+col*4;
    V v=*reinterpret_cast<const V*>(x+offset);
    if constexpr(Gated){
        V u=*reinterpret_cast<const V*>(x+offset+k/2);
        v=make_uint4(silu_mul(v.x,u.x),silu_mul(v.y,u.y),silu_mul(v.z,u.z),silu_mul(v.w,u.w));
    }
    encode_vector(v, first, second, s);
}

// One CTA per 2048-wide row. Preserve both native BF16 rounding points
// (residual add and weighted RMSNorm) without materializing the latter.
template<int Group>
__global__ void norm_quant(const V* x, V* residual, const V* weight, U* low, float* scales, float eps) {
    int row = blockIdx.x, col = threadIdx.x, idx = row * 256 + col;
    V a = x[idx], r = residual[idx], w = weight[col];
    U sum[4], norm[4];
    float variance = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        // Packed BF16 addition on SM86 via a unit multiplier.
        asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(sum[j])
            : "r"(word(a,j)), "r"(0x3f803f80u), "r"(word(r,j)));
        float l = __uint_as_float(sum[j] << 16), h = __uint_as_float(sum[j] & 0xffff0000u);
        variance += l*l + h*h;
    }
    residual[idx] = make_uint4(sum[0], sum[1], sum[2], sum[3]);
    using Reduce = cub::BlockReduce<float,256>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float inverse;
    float total = Reduce(scratch).Sum(variance);
    if (!col) inverse = rsqrtf(total / 2048.f + eps);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        U scale = word(w,j);
        float l = __uint_as_float(sum[j] << 16), h = __uint_as_float(sum[j] & 0xffff0000u);
        norm[j] = pair(l*inverse*__uint_as_float(scale << 16),
                       h*inverse*__uint_as_float(scale & 0xffff0000u));
    }
    U first, second;
    float s;
    encode_vector<Group>(make_uint4(norm[0], norm[1], norm[2], norm[3]), first, second, s);
    // Match gather's 16 x 32 IMMA layout, interleaving rows r and r+8.
    int tile = row / 16 * 64 + col / 4;
    int offset = (tile * 32 + row % 8 * 4 + col % 4) * 4 + row % 16 / 8;
    low[offset] = first;
    low[offset + 2] = second;
    if (!(col % 4)) scales[tile * 16 + row % 16] = s;
}


__device__ __forceinline__ void add_dot(int4 &d,V a,U w) {
    asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%8},{%0,%1,%2,%3};"
        :"+r"(d.x),"+r"(d.y),"+r"(d.z),"+r"(d.w)
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(w));
}

template<int Count,int M,int Width,int Unroll>
__global__ void paired_proj(const V* low,const uint2* weight,const float* as,const H* ws,U* out,int m){
    constexpr int K=2048,n=16384,W=2,tiles=K/32;
    __shared__ float4 scratch[M*2*Width*(W-1)*32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, r=lane/4,h=lane%4;
    int panels=m/(16*M);
    int t=blockIdx.x%panels*M,col=blockIdx.x/panels*Width;
    float4 accum[M][2*Width]={};
    #pragma unroll Unroll
    for(int g=warp*Count;g<tiles;g+=W*Count){
        V a[M][Count];
        float sa[M],sb[M];
        #pragma unroll
        for(int p=0;p<M;p++){
            int i=(t+p)*tiles+g;
            #pragma unroll
            for(int d=0;d<Count;d++)a[p][d]=low[(i+d)*32+lane];
            sa[p]=as[i*16+r];
            sb[p]=as[i*16+8+r];
        }
        #pragma unroll
        for(int u=0;u<Width;u++){
            uint2 b[Count];
            #pragma unroll
            for(int d=0;d<Count;d++) b[d]=weight[((col/16*tiles+g+d)*16+col%16+u)*32+lane];
            #pragma unroll
            for(int j=0;j<2;j++){
                int ci=(col%16+u)*16+j*8+2*h;
                auto s=*reinterpret_cast<const __nv_bfloat162*>(ws+(col/16*(K/128)+g/4)*256+ci);
                float2 f=__bfloat1622float2(s);
                #pragma unroll
                for(int p=0;p<M;p++){
                    int4 v={};
                    #pragma unroll
                    for(int d=0;d<Count;d++)add_dot(v,a[p][d],j?b[d].y:b[d].x);
                    float4& z=accum[p][2*u+j];
                    z.x+=v.x*(sa[p]*f.x); z.y+=v.y*(sa[p]*f.y);
                    z.z+=v.z*(sb[p]*f.x); z.w+=v.w*(sb[p]*f.y);
                }
            }
        }
    }
    #pragma unroll
    for(int p=0;p<M;p++)
        #pragma unroll
        for(int j=0;j<2*Width;j++)
            if(warp)scratch[((p*2*Width+j)*(W-1)+warp-1)*32+lane]=accum[p][j];
    __syncthreads();
    if(warp)return;
    #pragma unroll
    for(int p=0;p<M;p++){
        int row=(t+p)*16+r;
        #pragma unroll
        for(int j=0;j<2*Width;j++){
            float4 z=accum[p][j];
            #pragma unroll
            for(int w=0;w<W-1;++w){
                float4 f=scratch[((p*2*Width+j)*(W-1)+w)*32+lane];
                z.x+=f.x; z.y+=f.y; z.z+=f.z; z.w+=f.w;
            }
            int c=col*8+j*4+h;
            out[row*(n/2)+c]=pair(z.x,z.y);
            out[(row+8)*(n/2)+c]=pair(z.z,z.w);
        }
    }
}

template<int Group> int run(cudaStream_t stream, const V* x,V* residual,const V* norm,
                const uint2* wl,const H* ws,V* lo,float* as,U* out,int m,int n,int w,int code,float eps){
    if(n!=16384 || w!=2 || m%16!=0)return -1;
    norm_quant<Group><<<m,256,0,stream>>>(x,residual,norm,reinterpret_cast<U*>(lo),as,eps);
    if(m%32)
        paired_proj<Group/32,1,2,4><<<m/16*512,64,0,stream>>>(lo,wl,as,ws,out,m);
    else
        paired_proj<Group/32,2,2,2><<<m/32*512,64,0,stream>>>(lo,wl,as,ws,out,m);
    return cudaGetLastError();
}
}

extern "C" int grouped_64(cudaStream_t stream, const V* x, V* residual, const V* norm,
              const uint2* wl,const H* ws,V* lo,float* as,U* out,int m,int n,int w,int code,float eps) {
    return run<64>(stream,x,residual,norm,wl,ws,lo,as,out,m,n,w,code,eps);
}

extern "C" int grouped_128(cudaStream_t stream, const V* x, V* residual, const V* norm,
              const uint2* wl,const H* ws,V* lo,float* as,U* out,int m,int n,int w,int code,float eps) {
    return run<128>(stream,x,residual,norm,wl,ws,lo,as,out,m,n,w,code,eps);
}
