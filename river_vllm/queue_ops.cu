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

__device__ __forceinline__ void encode_vector(V v, U &first, U &second, float &s) {
    float vals[8],lo=0,hi=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        vals[i]=__uint_as_float((i&1)?(word(v,i/2)&0xffff0000U):(word(v,i/2)<<16));
        lo=fminf(lo,vals[i]); hi=fmaxf(hi,vals[i]);
    }
    #pragma unroll
    for(int i=1;i<=2;i++){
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
    encode_vector(make_uint4(norm[0], norm[1], norm[2], norm[3]), first, second, s);
    // Match gather's 16 x 32 IMMA layout, interleaving rows r and r+8.
    int tile = row / 16 * 64 + col / 4;
    int offset = (tile * 32 + row % 8 * 4 + col % 4) * 4 + row % 16 / 8;
    low[offset] = first;
    low[offset + 2] = second;
    if (!(col % 4)) scales[tile * 16 + row % 16] = s;
}

template<bool Tail,bool Gated>
__global__ void gather(const U*x,const int*rows,const int*counts,V *high,V *low,float*scales,int m,int k) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    int k32=k/32, panel=warp/k32, col=warp%k32, r=lane/4;
    int nh=Tail?0:counts[0], ph=(nh+15)/16;
    if(panel<ph){
        int row0=max(0,rows[panel*16+r]),row1=max(0,rows[panel*16+r+8]);
        int base=col*16+lane%4, stride=Gated?k:k/2;
        #pragma unroll
        for(int h=0;h<2;++h){
            int p=row0*stride+base+h*8,q=row1*stride+base+h*8;
            V v=make_uint4(x[p],x[q],x[p+4],x[q+4]);
            if constexpr(Gated)
                v=make_uint4(silu_mul(v.x,x[p+k/2]),silu_mul(v.y,x[q+k/2]),
                             silu_mul(v.z,x[p+k/2+4]),silu_mul(v.w,x[q+k/2+4]));
            high[(warp*2+h)*32+lane]=v;
        }
        return;
    }
    if((panel-ph)*16 >= m-nh)return;
    int a=panel*16+r,b=a+8;
    if constexpr(!Tail){a=rows[a];b=rows[b];}
    a=max(0,min(m-1,a));b=max(0,min(m-1,b));
    int off=col*4+lane%4;
    V v;
    float sa,sb;
    encode<Gated>(x,a,off,k,v.x,v.z,sa);
    if(m-nh-(panel-ph)*16>8) encode<Gated>(x,b,off,k,v.y,v.w,sb);
    else {v.y=v.w=0; sb=0;}
    low[warp*32+lane]=v;
    if(!(lane%4)){
        scales[warp*16+r]=sa;
        scales[warp*16+r+8]=sb;
    }
}

__device__ __forceinline__ int4 imul(V a,U w){
    int4 d;
    asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%8},{0,0,0,0};"
        :"=r"(d.x),"=r"(d.y),"=r"(d.z),"=r"(d.w)
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(w));
    return d;
}
// Flip the two operands of IMMA. One CTA owns 8 rows x (16*C) columns.
// Low activations are packed exactly as before, with the second row half unused.
template<int W,int C>
__device__ __forceinline__ void narrow(const V* low,const U* wl,const float* as,const H* ws,
                     const int* rows,U* out,int m,int k,int n,int t,int col,float4* scratch) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
    float4 accum[C]={};
    const int tiles=k/32;
    #pragma unroll 2
    for(int g=warp;g<tiles;g+=W){
        int i=t*tiles+g;
        V a=low[i*32+lane];
        float2 ab=reinterpret_cast<const float2*>(as)[i*8+h];
        #pragma unroll
        for(int u=0;u<C;u++){
            uint2 w=reinterpret_cast<const uint2*>(wl)[((col/16*tiles+g)*16+col%16+u)*32+lane];
            int4 d;
            asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                "{%0,%1,%2,%3},{%4,%5,%4,%5},{%6,%7},{0,0,0,0};"
                :"=r"(d.x),"=r"(d.y),"=r"(d.z),"=r"(d.w)
                :"r"(w.x),"r"(w.y),"r"(a.x),"r"(a.z));
            int ci=(col/16*(k/128)+g/4)*256+(col%16+u)*16+r;
            float sa=__bfloat162float(ws[ci]),sb=__bfloat162float(ws[ci+8]);
            float4 &z=accum[u];
            z.x+=d.x*(ab.x*sa); z.y+=d.y*(ab.y*sa);
            z.z+=d.z*(ab.x*sb); z.w+=d.w*(ab.y*sb);
        }
    }
    #pragma unroll
    for(int j=0;j<C;j++)
        if(warp)scratch[(j*(W-1)+warp-1)*32+lane]=accum[j];
    __syncthreads();
    if(warp)return;
    int a=rows[t*16+2*h],b=rows[t*16+2*h+1];
    H* dst=reinterpret_cast<H*>(out);
    #pragma unroll
    for(int j=0;j<C;j++){
        float4 z=accum[j];
        #pragma unroll
        for(int w=0;w<W-1;++w){
            float4 f=scratch[(j*(W-1)+w)*32+lane];
            z.x+=f.x;z.y+=f.y;z.z+=f.z;z.w+=f.w;
        }
        int c=(col+j)*16+r;
        if(unsigned(a)<unsigned(m)){dst[a*n+c]=__float2bfloat16(z.x);dst[a*n+c+8]=__float2bfloat16(z.z);}
        if(unsigned(b)<unsigned(m)){dst[b*n+c]=__float2bfloat16(z.y);dst[b*n+c+8]=__float2bfloat16(z.w);}
    }
}

// Tile queues run concurrently in the same grid. The short-queue variant
// omits redundant work groups when BF16 fills the last partially used tile.
enum Queue { General, FewLow, FewHigh };
template<Queue Type, int W, int Width, int M, int C, int B>
__global__ void mixed_gemm(const V*high,const V*wh,const V *low,const U *wl,
        const float *as,const H *ws,const int *rows,const int *counts,U*out,int m,int k,int n) {
    static_assert(M*C>=Width && (M*C)%Width==0);
    constexpr int stride=M*C/Width;
    __shared__ float4 scratch[2*M*C*(W-1)*32];
    constexpr int panels=(Type==FewLow ? B/16/stride : B/16)+1;
    int t=blockIdx.x%panels,col=blockIdx.x/panels*Width;
    int nh=counts[0], ph=(nh+15)/16;
    if constexpr(Type==FewLow){
        if(t<panels-1){
            int first=(t*stride)/M*M;
            product<M,W,C>(high+first*(k/16)*32,wh,rows+first*16,
                            out,B,n,k/16,col+(t*stride%M/stride)*C,scratch);
            return;
        }
        t=B/16;
    } else if constexpr(Type==FewHigh) {
        if(t==0){
            product<1,W,Width>(high,wh,rows,out,B,n,k/16,col,scratch);
            return;
        }
    } else if(t<ph) {
        int first=t/M*M;
        if(first+M<=ph){
            if(t%stride)return;
            product<M,W,C>(high+first*(k/16)*32,wh,rows+first*16,
                           out,m,n,k/16,col+(t%M/stride)*C,scratch);
        } else {
            product<1,W,Width>(high+t*(k/16)*32,wh,rows+t*16,
                               out,m,n,k/16,col,scratch);
        }
        return;
    }
    int remaining=m-nh-(t-ph)*16;
    if(remaining<=0)return;
    if(remaining<=8) {
        narrow<W,Width>(low,wl,as,ws,rows,out,m,k,n,t,col,scratch);
        return;
    }
    int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
    float4 accum[2*Width]={};
    const int tiles=k/32;
    #pragma unroll 2
    for(int g=warp;g<tiles;g+=W){
        int i=t*tiles+g;
        V a=low[i*32+lane];
        float sa=as[i*16+r],sb=as[i*16+8+r];
        #pragma unroll
        for(int u=0;u<Width;u++){
            uint2 b=reinterpret_cast<const uint2*>(wl)[((col/16*tiles+g)*16+col%16+u)*32+lane];
            #pragma unroll
            for(int j=0;j<2;j++){
                int4 val=imul(a,j?b.y:b.x);
                int ci=(col%16+u)*16+j*8+2*h;
                __nv_bfloat162 s=*reinterpret_cast<const __nv_bfloat162*>(ws+(col/16*(k/128)+g/4)*256+ci);
                float2 f=__bfloat1622float2(s);
                float4 &z=accum[2*u+j];
                z.x+=val.x*(sa*f.x); z.y+=val.y*(sa*f.y);
                z.z+=val.z*(sb*f.x); z.w+=val.w*(sb*f.y);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<2*Width;j++)
        if(warp)scratch[(j*(W-1)+warp-1)*32+lane]=accum[j];
    __syncthreads();
    if(warp)return;
    int a=t*16+r,b=a+8;
    {a=rows[a];b=rows[b];}
    #pragma unroll
    for(int j=0;j<2*Width;j++){
        float4 z=accum[j];
        #pragma unroll
        for(int w=0;w<W-1;++w){
            float4 f=scratch[(j*(W-1)+w)*32+lane];
            z.x+=f.x;z.y+=f.y;z.z+=f.z;z.w+=f.w;
        }
        int c=col*8+j*4+h;
        if(unsigned(a)<unsigned(m))out[a*(n/2)+c]=pair(z.x,z.y);
        if(unsigned(b)<unsigned(m))out[b*(n/2)+c]=pair(z.z,z.w);
    }
}
// Process M adjacent ready tiles in one CTA, sharing weights and column scales.
template<int W, int Width, int M, int K=0, int Unroll=2, bool Parallel=false, bool Reuse=false>
__device__ __forceinline__ void packed_body(const V* low, const uint2* weight, const float* as,
                                            const H* ws, U* out, int m, int n, int runtime_k) {
    static_assert(!Reuse || (W==2 && K>0 && K%128==0));
    __shared__ float4 scratch[M*2*Width*(Parallel ? W : W-1)*32];
    const int k=K ? K : runtime_k;
    const int panels=m/(16*M), tiles=k/32;
    int t=blockIdx.x%panels*M, col=blockIdx.x/panels*Width;
    int lane=threadIdx.x%32, warp=threadIdx.x/32, r=lane/4, h=lane%4;
    float4 accum[M][2*Width]={};
    // Two warps visit consecutive G32 groups. Each even base and base+1
    // use the same G128 weight scale. Expose this to the unrolled loop
    // without changing the activation scale or the order of any dot.
    #pragma unroll Unroll
    for(int base=Reuse ? 0 : warp;base<tiles;base+=W){
        const int g=Reuse ? base+warp : base;
        V a[M];
        float sa[M], sb[M];
        #pragma unroll
        for(int p=0;p<M;p++){
            int i=(t+p)*tiles+g;
            a[p]=low[i*32+lane];
            sa[p]=as[i*16+r];
            sb[p]=as[i*16+8+r];
        }
        #pragma unroll
        for(int u=0;u<Width;u++){
            uint2 b=weight[((col/16*tiles+g)*16+col%16+u)*32+lane];
            #pragma unroll
            for(int j=0;j<2;j++){
                int ci=(col%16+u)*16+j*8+2*h;
                auto s=*reinterpret_cast<const __nv_bfloat162*>(ws+(col/16*(k/128)+base/4)*256+ci);
                float2 f=__bfloat1622float2(s);
                #pragma unroll
                for(int p=0;p<M;p++){
                    int4 v=imul(a[p],j?b.y:b.x);
                    float4& z=accum[p][2*u+j];
                    z.x+=v.x*(sa[p]*f.x); z.y+=v.y*(sa[p]*f.y);
                    z.z+=v.z*(sb[p]*f.x); z.w+=v.w*(sb[p]*f.y);
                }
            }
        }
    }
    if constexpr (Parallel) {
        // Share the epilogue across all warps. Every reduction still adds
        // K stripes in exactly the same FP32 order as the single-warp path.
        constexpr int Fragments = M * 2 * Width;
        static_assert(Fragments % W == 0);
        #pragma unroll
        for(int j=0;j<Fragments;j++)
            scratch[(j*W+warp)*32+lane]=accum[j/(2*Width)][j%(2*Width)];
        __syncthreads();
        #pragma unroll
        for(int j=warp;j<Fragments;j+=W){
            float4 z=scratch[j*W*32+lane];
            #pragma unroll
            for(int w=1;w<W;w++){
                float4 f=scratch[(j*W+w)*32+lane];
                z.x+=f.x; z.y+=f.y; z.z+=f.z; z.w+=f.w;
            }
            int c=col*8+j%(2*Width)*4+h;
            int row=(t+j/(2*Width))*16+r;
            out[row*(n/2)+c]=pair(z.x,z.y);
            out[(row+8)*(n/2)+c]=pair(z.z,z.w);
        }
        return;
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
template<int W, int Width, int M, int K=0, int Unroll=2>
__global__ void packed_gemm(const V* low, const uint2* weight, const float* as,
                            const H* ws, U* out, int m, int n, int k) {
    packed_body<W,Width,M,K,Unroll>(low,weight,as,ws,out,m,n,k);
}

template<int K, int W, int Width, int M, int R, bool Parallel, int Blocks>
__global__ void __launch_bounds__(32*W, Blocks)
tuned_gemm(const V* low, const uint2* weight, const float* as, const H* ws, U* out, int m, int n) {
    packed_body<W,Width,M,K,R,Parallel,W==2>(low,weight,as,ws,out,m,n,K);
}

int launch_packed(cudaStream_t stream, const U* wl, const H* ws, V* lo, float* as, U* out,
                  int m, int k, int n, int w, int code) {
    int mult=code/10, width=code%10;
    if(!mult||m%(16*mult)||!width||n%(16*width))return -1;
    int grid=m/(16*mult)*n/(16*width);
    // Each Gate/Up block processes two panels. Double the column
    // tile at B128 while keeping two warps and the same K stripes.
    if (m==64 && k==2048 && n==16384 && w==2 && code==12) {
        tuned_gemm<2048,2,2,2,8,false,8><<<grid/2,64,0,stream>>>(
            lo,reinterpret_cast<const uint2*>(wl),as,ws,out,m,n);
        return cudaGetLastError();
    }
    if (m==128 && k==2048 && n==16384 && w==2 && code==22) {
        tuned_gemm<2048,2,4,2,8,false,8><<<grid/2,64,0,stream>>>(
            lo,reinterpret_cast<const uint2*>(wl),as,ws,out,m,n);
        return cudaGetLastError();
    }
    if (m==128 && n==2048 && w==4 && code==24) {
        if (k==8192) {
            tuned_gemm<8192,4,4,2,2,true,1><<<grid,128,0,stream>>>(
                lo,reinterpret_cast<const uint2*>(wl),as,ws,out,m,n);
            return cudaGetLastError();
        }
        if (k==2048) {
            tuned_gemm<2048,4,4,2,2,true,1><<<grid,128,0,stream>>>(
                lo,reinterpret_cast<const uint2*>(wl),as,ws,out,m,n);
            return cudaGetLastError();
        }
    }
    // Specialize K and pipeline several G32 groups on SM86. Keep the same
    // warp count, per-warp K stripe and final FP32 reduction order.
    #define PIPE(K,W,C,M,R) if(k==K && w==W && code==10*M+C) { \
        packed_gemm<W,C,M,K,R><<<grid,32*W,0,stream>>>(lo,reinterpret_cast<const uint2*>(wl),as,ws,out,m,n,k); \
        return cudaGetLastError(); }
    PIPE(2048,2,2,1,8)
    PIPE(2048,2,2,2,4)
    PIPE(2048,8,2,2,4)
    PIPE(8192,8,2,2,4)
    PIPE(2048,4,4,2,2)
    PIPE(8192,4,4,2,2)
    #undef PIPE
    #define TRY(W,C,M) if(w==W && code==10*M+C) {packed_gemm<W,C,M><<<grid,32*W,0,stream>>>(lo,reinterpret_cast<const uint2*>(wl),as,ws,out,m,n,k); return cudaGetLastError();}
    TRY(2,1,1) TRY(2,2,1) TRY(2,4,1) TRY(4,1,1) TRY(4,2,1) TRY(4,4,1) TRY(8,1,1) TRY(8,2,1)
    TRY(2,1,2) TRY(2,2,2) TRY(2,4,2) TRY(4,1,2) TRY(4,2,2) TRY(4,4,2) TRY(8,1,2) TRY(8,2,2)
    TRY(2,1,4) TRY(2,2,4) TRY(4,1,4) TRY(4,2,4) TRY(8,1,4)
    #undef TRY
    return -1;
}
}

extern "C" int queue_tail(cudaStream_t stream,const U*x,const V*wh,const U*wl,const H*ws,
                      const int*rows,const int*counts,V*hi,V*lo,float*as,U*out,
                      int m,int k,int n,int tail,int gated,int w,int code){
    if (!tail || m % 16) return -1;
    int blocks=m/16*(k/32)/4;
    if(gated) gather<true,true><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    else gather<true,false><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    return launch_packed(stream,wl,ws,lo,as,out,m,k,n,w,code);
}

extern "C" int queue_norm_tail(cudaStream_t stream, const V* x, V* residual, const V* weight,
                               const U* wl, const H* ws, V* lo, float* as, U* out,
                               int m, int n, int w, int code, float eps) {
    if (m % 16) return -1;
    norm_quant<<<m,256,0,stream>>>(x,residual,weight,reinterpret_cast<U*>(lo),as,eps);
    return launch_packed(stream,wl,ws,lo,as,out,m,2048,n,w,code);
}

// Only instantiate combinations actually used by the measured policy.
extern "C" int queue_mixed(cudaStream_t stream,const U*x,const V*wh,const U*wl,const H*ws,
                      const int*rows,const int*counts,V*hi,V*lo,float*as,U*out,
                      int m,int k,int n,int family,int gated,int w,int mode){
    int blocks=(m/16+1)*(k/32)/4;
    if(gated)gather<false,true><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    else gather<false,false><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    #define QUEUE(F,W,L,M,C,B) if(m==B && family==F && w==W && mode==100*M+10*C+L) { \
        int grid=(B/16/(F==FewLow ? M*C/L : 1)+1)*n/(16*L); \
        mixed_gemm<F,W,L,M,C,B><<<grid,32*W,0,stream>>>(hi,wh,lo,wl,as,ws,rows,counts,out,m,k,n); \
        return cudaGetLastError(); }
    QUEUE(FewHigh,2,2,1,2,64)
    QUEUE(FewHigh,2,4,1,4,128)
    QUEUE(FewHigh,4,2,1,2,64)
    QUEUE(FewHigh,8,2,1,2,64)
    QUEUE(FewLow,2,4,4,2,128)
    QUEUE(FewLow,2,4,4,2,64)
    QUEUE(FewLow,4,2,2,1,64)
    QUEUE(FewLow,4,4,2,4,128)
    QUEUE(FewLow,4,4,4,2,128)
    QUEUE(FewLow,8,4,4,1,64)
    QUEUE(General,2,2,2,1,64)
    QUEUE(General,2,4,2,2,128)
    QUEUE(General,4,2,2,1,64)
    QUEUE(General,4,4,2,2,128)
    QUEUE(General,4,4,2,4,128)
    QUEUE(General,4,4,4,2,128)
    QUEUE(General,8,2,2,1,64)
    QUEUE(General,8,4,2,2,64)
    QUEUE(General,8,4,4,1,64)
    return -1;
}
// Stable high and low ranks for the whole batch, then publish the five-way graph decision.
template<int B>
__global__ void route(const __nv_bfloat16* scores,const int64_t* slots,int* depths,
                      int* rows,int* counts,float threshold,int depth,cudaGraphConditionalHandle handle){
    constexpr int chunks=B/32;
    unsigned mask[chunks];
    int lane=threadIdx.x;
    int total=0,passed=0;
    #pragma unroll
    for(int j=0;j<chunks;j++){
        int i=lane+j*32;
        bool valid=slots[i]>=0;
        int d=depth==1?16:depths[i];
        if(d==16 && __bfloat162float(scores[i])>threshold)d=depth;
        if(!valid)d=0;
        depths[i]=d;
        mask[j]=__ballot_sync(0xffffffff,d==16);
        total+=__popc(mask[j]);
        passed+=__popc(__ballot_sync(0xffffffff,valid && d!=16));
    }
    int offset=(total+15)&~15, high=0;
    #pragma unroll
    for(int j=0;j<chunks;j++){
        int i=lane+j*32;
        int rank=high+__popc(mask[j]&((1u<<lane)-1));
        rows[(mask[j]>>lane)&1 ? rank : offset+i-rank]=i;
        high+=__popc(mask[j]);
    }
    if(total+lane<offset)rows[total+lane]=-1;
    if(lane+offset-total<32)rows[offset+B-total+lane]=-1;
    if(!lane){
        counts[0]=total;
        counts[1]=B-total;
        cudaGraphSetConditional(handle,total==0?2:passed==0?0:B-total<16?3:total<16?4:1);
    }
}
extern "C" int launch_route(cudaStream_t stream,const __nv_bfloat16* scores,const int64_t* slots,
                         int* depths,int* rows,int* counts,float threshold,int depth,
                         cudaGraphConditionalHandle handle,int b){
    if(b==64)route<64><<<1,32,0,stream>>>(scores,slots,depths,rows,counts,threshold,depth,handle);
    else if(b==128)route<128><<<1,32,0,stream>>>(scores,slots,depths,rows,counts,threshold,depth,handle);
    else return -1;
    return cudaGetLastError();
}
