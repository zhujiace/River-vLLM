// Reuse River's BF16 MMA and row placement, and the vLLM-compatible SwiGLU rounding.
#include "stripe.cuh"
#include "codec.cuh"
namespace {
template<int Mode,int M,int C,int W>
__device__ __forceinline__ void extended_product(const V* a,const V* wh,const U* wl,
        const int* rows,U* out,int m,int n,int k16,int col,float4* sm) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    float4 acc[M][2*C]={};
    int total=k16*(n/16);
    U base=Mode==0?0:reinterpret_cast<const U*>(wh)[(col>=n/32)*16+(lane%16)];
    #pragma unroll 2
    for(int i=warp;i<k16;i+=W){
        V act[M];
        #pragma unroll
        for(int p=0;p<M;p++)act[p]=a[(p*k16+i)*32+lane];
        #pragma unroll
        for(int u=0;u<C;u++){
            int tile=(col/16*k16+i)*16+col%16+u;
            V b=recover<Mode>(wh,wl,tile,lane,total,base);
            #pragma unroll
            for(int p=0;p<M;p++){
                mma(acc[p][2*u],act[p],b.x,b.y);
                mma(acc[p][2*u+1],act[p],b.z,b.w);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<M*2*C;j++)
        if(warp) sm[(j*(W-1)+warp-1)*32+lane]=acc[j/(2*C)][j%(2*C)];
    __syncthreads();
    if(warp)return;
    #pragma unroll
    for(int j=0;j<M*2*C;j++){
        float4 sum=acc[j/(2*C)][j%(2*C)];
        #pragma unroll
        for(int h=0;h<W-1;h++){
            float4 v=sm[(j*(W-1)+h)*32+lane];
            sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
        }
        int i=16*(j/(2*C))+lane/4,c=col*8+(j%(2*C))*4+lane%4;
        int r0=rows[i],r1=rows[i+8];
        if(unsigned(r0)<unsigned(m))out[r0*(n/2)+c]=pair(sum.x,sum.y);
        if(unsigned(r1)<unsigned(m))out[r1*(n/2)+c]=pair(sum.z,sum.w);
    }
}

}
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
    first=second=0;
    // Exact signed decomposition of the affine code. Negate scale for z=0
    // so the two signed nibbles always suffice even for a positive 15.
    #pragma unroll
    for(int i=0;i<8;i++){
        int q=__float2int_rd(__fdiv_rn(vals[i],s)+0.5f);
        int c=min(15,max(0,q+z))-z;
        if(!z)c=-c;
        int a=min(7,max(-8,c));
        first|=(a&15)<<(4*i);
        second|=((c-a)&15)<<(4*i);
    }
    if(!z)s=-s;
}

template<bool Tail,bool Gated>
__global__ void gather(const U*x,const int*rows,const int*counts,V *high,V *low,float*scales,int m,int k) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    int k32=k/32, panel=warp/k32, col=warp%k32, r=lane/4;
    int nh=counts[0], ph=m/16;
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
#include "eight_stripe.cuh"
template<int W,int Width,int M,int C,int B>
__global__ void gemm(const V*high,const V*wh,const V *low,const U *wl,
                     const float *as,const H *ws,const int *rows,const int *counts,U*out,int m,int k,int n){
    static_assert(C<=Width && M*C>=Width && (M*C)%Width==0);
    constexpr int stride=M*C/Width;
    __shared__ float4 scratch[2*M*C*(W-1)*32];
    constexpr int panels=B/16/stride+1;
    int section=blockIdx.x%panels,col=blockIdx.x/panels*Width;
    if(section<panels-1){
        int first=(section*stride)/M*M;
        extended_product<7,M,C,W>(high+first*(k/16)*32,wh,wl,rows+first*16,
                              out,B,n,k/16,col+(section*stride%M/stride)*C,scratch);
        return;
    }
    constexpr int t=B/16;
    if(counts[1]<=8) {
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
}
extern "C" int project4(cudaStream_t stream,const U*x,const V*wh,const U*wl,const H*ws,
                      const int*rows,const int*counts,V*hi,V*lo,float*as,U*out,
                      int m,int k,int n,int tail,int gated,int w,int width){
    int mode=width; width=mode%10; if(tail)return -1;
    int panels=(m+15)/16+(!tail);
    int blocks=panels*(k/32)/4;
    if(tail)gather<true,false><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    else if(gated)gather<false,true><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    else gather<false,false><<<blocks,128,0,stream>>>(x,rows,counts,hi,lo,as,m,k);
    

    #define GO(W,L,M,C,B) if(m==B && w==W && mode==100*M+10*C+L) { \
        gemm<W,L,M,C,B><<<(B/16/(M*C/L)+1)*n/(16*L),32*W,0,stream>>>(hi,wh,lo,wl,as,ws,rows,counts,out,m,k,n); \
        return cudaGetLastError(); }
    GO(4,2,2,1,64)
    GO(4,2,4,1,64)
    GO(4,4,4,1,64)
    GO(4,2,2,2,64)
    GO(4,4,2,2,64)
    GO(8,2,2,1,64)
    GO(8,2,4,1,64)
    GO(8,4,4,1,64)
    GO(8,2,2,2,64)
    GO(8,4,2,2,64)
    GO(4,2,2,1,128)
    GO(4,2,4,1,128)
    GO(4,4,4,1,128)
    GO(4,2,2,2,128)
    GO(4,4,2,2,128)
    return -1;
}
