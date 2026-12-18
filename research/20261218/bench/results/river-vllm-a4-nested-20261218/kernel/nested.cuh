// A warp consumes one 16x16 panel. The W4A4 branch reads these same GPTQ
// nibbles directly in IMMA order. The BF16 branch also reads a residual.
namespace {
__device__ __forceinline__ U w4_codes(const U* wl,int tile,int lane) {
    int half=(tile>>4)&1;
    int t=(tile>>5)*16+(tile&15);
    const V v=reinterpret_cast<const V*>(wl)[t*16+(lane/4)*2+half];
    U sel=0x40+17*(lane%4);
    return (__byte_perm(v.x,v.z,sel)&65535u)|(__byte_perm(v.y,v.w,sel)<<16);
}
__device__ __forceinline__ U fma2(U a,U b,U c){
    U z;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;":"=r"(z):"r"(a),"r"(b),"r"(c));
    return z;
}
__device__ __forceinline__ U decode4(U x){
    // x contains two unsigned consecutive nibbles with zero-point 8.
    U b=0x43004300u|(x&15u)|((x&240u)<<12);
    return fma2(b,0x3f803f80u,0xc308c308u);
}
template<int Bits>
__device__ __forceinline__ V recover(const V* wh,const U* wl,const U* ws,int tile,int lane,int total) {
    if constexpr(Bits==0)return __ldcg(wh+tile*32+lane);
    const U* data=reinterpret_cast<const U*>(wh);
    const U* steps=data+(Bits==7?64:32)*total;
    int off=((tile>>7)*16+(tile&15))*8;
    U q=w4_codes(wl,tile,lane)^0x88888888u;
    uint2 r;
    if constexpr(Bits==7) r=__ldcg(reinterpret_cast<const uint2*>(data)+tile*32+lane);
    else r.x=__ldcg(data+tile*32+lane);
    U z[4];
    #pragma unroll
    for(int j=0;j<2;j++) {
        int i=off+4*j+lane/8;
        U s=__ldg(ws+i), t=__ldg(steps+i);
        s=__byte_perm(s,s,(lane&4)?0x3232:0x1010);
        t=__byte_perm(t,t,(lane&4)?0x3232:0x1010);
        #pragma unroll
        for(int a=0;a<2;a++){
            int h=j*2+a;
            U v;
            if constexpr(Bits==7){
                U raw=__byte_perm(j?r.y:r.x,0x43434343u,a?0x4342:0x4140);
                v=fma2(raw,0x3f803f80u,0xc340c340u);
            } else v=decode4(r.x>>(8*h));
            U corr=fma2(v,t,0);
            z[h]=fma2(decode4(q>>(8*h)),s,corr);
        }
    }
    return make_uint4(z[0],z[1],z[2],z[3]);
}
template<int Mode,int M,int C>
__device__ __forceinline__ void decode_product(const V* a,const V* wh,const U* wl,const U* ws,
        const int* rows,U* out,int m,int n,int k16,int col,float4* sm) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    float4 acc[M][2*C]={};
    int total=k16*(n/16);
    #pragma unroll 2
    for(int i=warp;i<k16;i+=2){
        V act[M];
        #pragma unroll
        for(int p=0;p<M;p++)act[p]=a[(p*k16+i)*32+lane];
        #pragma unroll
        for(int u=0;u<C;u++){
            int tile=(col/16*k16+i)*16+col%16+u;
            V b=recover<Mode>(wh,wl,ws,tile,lane,total);
            #pragma unroll
            for(int p=0;p<M;p++){
                mma(acc[p][2*u],act[p],b.x,b.y);
                mma(acc[p][2*u+1],act[p],b.z,b.w);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<M*2*C;j++)
        if(warp) sm[j*32+lane]=acc[j/(2*C)][j%(2*C)];
    __syncthreads();
    if(warp)return;
    #pragma unroll
    for(int j=0;j<M*2*C;j++){
        float4 sum=acc[j/(2*C)][j%(2*C)],v=sm[j*32+lane];
        sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
        int i=16*(j/(2*C))+lane/4,c=col*8+(j%(2*C))*4+lane%4;
        int r0=rows[i],r1=rows[i+8];
        if(unsigned(r0)<unsigned(m))out[r0*(n/2)+c]=pair(sum.x,sum.y);
        if(unsigned(r1)<unsigned(m))out[r1*(n/2)+c]=pair(sum.z,sum.w);
    }
}
template<int B>
__global__ void unpack(const V* wh,const U* wl,const U* ws,V* output,int total){
    int lane=threadIdx.x%32,tile=blockIdx.x*4+threadIdx.x/32;
    output[tile*32+lane]=recover<B>(wh,wl,ws,tile,lane,total);
}
}
extern "C" int restore(cudaStream_t stream,const V* wh,const U* wl,const U* ws,V* out,int total,int b){
    if(b==7)unpack<7><<<total/4,128,0,stream>>>(wh,wl,ws,out,total);
    else if(b==4)unpack<4><<<total/4,128,0,stream>>>(wh,wl,ws,out,total);
    else return -1;
    return cudaGetLastError();
}
