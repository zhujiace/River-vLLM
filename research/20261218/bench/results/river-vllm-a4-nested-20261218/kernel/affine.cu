// Reuse River's BF16 MMA and row placement, and the vLLM-compatible SwiGLU rounding.
#include "share.cuh"
namespace {
using H=__nv_bfloat16;
struct Packed { uint4 a; };
template<bool Gated>
__device__ __forceinline__ void encode(const U *x,int row,int col,int k,U &first,U &second,float &s){
    int offset = row*(Gated?k:k/2)+col*4;
    V v=*reinterpret_cast<const V*>(x+offset);
    if constexpr(Gated){
        V u=*reinterpret_cast<const V*>(x+offset+k/2);
        v=make_uint4(silu_mul(v.x,u.x),silu_mul(v.y,u.y),silu_mul(v.z,u.z),silu_mul(v.w,u.w));
    }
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
    first=0;
    second=8-z;
    #pragma unroll
    for(int i=0;i<8;i++){
        int q=__float2int_rd(__fdiv_rn(vals[i],s)+0.5f);
        first|=((min(15,max(0,q+z))-8)&15)<<(4*i);
    }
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
    encode<Gated>(x,b,off,k,v.y,v.w,sb);
    reinterpret_cast<uint2*>(low)[warp*32+lane]=make_uint2(v.x,v.y);
    int* offsets=reinterpret_cast<int*>(scales+(m+16)*k/32);
    if(!(lane%4)){
        offsets[warp*16+r]=int(v.z);
        offsets[warp*16+r+8]=int(v.w);
    }
    if(!(lane%4)){
        scales[warp*16+r]=sa;
        scales[warp*16+r+8]=sb;
    }
}

__device__ __forceinline__ int4 imul32(uint2 a,U w){
    int4 d;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
        :"=r"(d.x),"=r"(d.y),"=r"(d.z),"=r"(d.w)
        :"r"(a.x),"r"(a.y),"r"(w));
    return d;
}
template<int W,int Width,bool Tail,int M,bool Wide>
__global__ void gemm(const V*high,const V*wh,const V *low,const U *wl,
                     const float *as,const H *ws,const int *rows,const int *counts,U*out,int m,int k,int n){
    __shared__ float4 scratch[(Wide?M:1)*2*Width*(W-1)*32];
    const int panels=(m+15)/16+(!Tail);
    int t=blockIdx.x%panels,col=blockIdx.x/panels*Width;
    int nh=Tail?0:counts[0], ph=(nh+15)/16;
    if constexpr(Wide){if(t<ph){
        // Skip redundant panels. Partial groups fall back to a 16-row product.
        if(t/M*M+M<=ph){
            if(t%M)return;
            product<false,M,W,Width>(high+t*(k/16)*32,wh,nullptr,
                rows+t*16,out,m,n,k/16,col,scratch);
            return;
        }
        product<false,1,W,Width>(high+t*(k/16)*32,wh,nullptr,rows+t*16,out,m,n,k/16,col,scratch);
        return;
    }
    } else if(t<ph){
        // Group M adjacent row panels. Each CTA now produces Width/M column
        // tiles for all M panels. Leave a short final group in the original layout.
        if constexpr (M>1) {
            int first=t/M*M;
            if (first+M<=ph) {
                product<false,M,W,Width/M>(high+first*(k/16)*32,wh,nullptr,
                    rows+first*16,out,m,n,k/16,col+(t%M)*(Width/M),scratch);
                return;
            }
        }
        product<false,1,W,Width>(high+t*(k/16)*32,wh,nullptr,rows+t*16,out,m,n,k/16,col,scratch);
        return;
    }
    if((t-ph)*16>=m-nh)return;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
    float4 accum[2*Width]={};
    const int tiles=k/32;
    #pragma unroll 2
    for(int g=warp;g<tiles;g+=W){
        int i=t*tiles+g;
        uint2 a=reinterpret_cast<const uint2*>(low)[i*32+lane];
        const int* offsets=reinterpret_cast<const int*>(as+(m+16)*k/32);
        int za=offsets[i*16+r],zb=offsets[i*16+r+8];
        float sa=as[i*16+r],sb=as[i*16+8+r];
        #pragma unroll
        for(int u=0;u<Width;u++){
            uint2 b=reinterpret_cast<const uint2*>(wl)[((col+u)*tiles+g)*32+lane];
            #pragma unroll
            for(int j=0;j<2;j++){
                int4 val=imul32(a,j?b.y:b.x);
                int ci=(col+u)*16+j*8+2*h;
                __nv_bfloat162 s=*reinterpret_cast<const __nv_bfloat162*>(ws+(g/4)*n+ci);
                float2 f=__bfloat1622float2(s);
                const short *sums=reinterpret_cast<const short*>(ws+(k/128)*n);
                short2 sum=*reinterpret_cast<const short2*>(sums+g*n+ci);
                val.x+=za*sum.x; val.y+=za*sum.y;
                val.z+=zb*sum.x; val.w+=zb*sum.y;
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
    if constexpr(!Tail){a=rows[a];b=rows[b];}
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
}
extern "C" int project4(cudaStream_t stream,const U*x,const V*wh,const U*wl,const H*ws,
                      const int*rows,const int*counts,V*hi,V*lo,float*as,U*out,
                      int m,int k,int n,int tail,int gated,int w,int width){
    int reuse=width/10; width%=10; if(tail)return -1;
    int panels=(m+15)/16+(!tail);
    int blocks=panels*(k/32)/4;
    if(tail)gather<true,false><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    else if(gated)gather<false,true><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    else gather<false,false><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    int grid=panels*n/(16*width);
    #define GO(W,C,M,B) gemm<W,C,false,M,B><<<grid,32*W,0,stream>>>(hi,wh,lo,wl,as,ws,rows,counts,out,m,k,n)
    if(m==64 && width==2) {
        if(w==2) GO(2,2,2,false);
        else if(w==4) GO(4,2,2,false);
        else if(w==8) GO(8,2,2,false);
        else return -1;
    } else if(m==128 && width==4) {
        if(w==2) GO(2,4,4,false);
        else if(w==4 && reuse==4) GO(4,4,4,true);
        else if(w==4 && reuse==2) GO(4,4,2,true);
        else return -1;
    } else return -1;
    return cudaGetLastError();
}
