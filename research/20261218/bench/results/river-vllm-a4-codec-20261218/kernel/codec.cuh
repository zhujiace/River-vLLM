// One warp consumes a 16x16 BF16 tile. The low CTA consumes the exact same
// signed GPTQ words directly in IMMA order. No decompression workspace.
namespace {
__device__ __forceinline__ U codes(const U* wl,int tile,int lane) {
    int half=(tile>>4)&1;
    int t=(tile>>5)*16+(tile&15);
    const V v=reinterpret_cast<const V*>(wl)[t*16+(lane/4)*2+half];
    return __byte_perm(v.x,v.z,0x40+17*(lane%4)) & 65535u |
           (__byte_perm(v.y,v.w,0x40+17*(lane%4))<<16);
}
template<int Mode>
__device__ __forceinline__ V delta8(const U* data,U q,int tile,int lane,int total,U base){
    uint2 d=__ldcg(reinterpret_cast<const uint2*>(data)+32*tile+lane);
    // Four neighbouring lanes share a bitmap and an exception stream pointer.
    uint2 head=__ldcg(reinterpret_cast<const uint2*>(data+64*total)+8*tile+lane/4);
    int bit=8*(lane%4);
    U mask=(head.x>>bit)&255;
    int pos=head.y+__popc(head.x&((1u<<bit)-1));
    const U* ptr=data+80*total+(pos>>2);
    U e0=__ldg(ptr), e1=__ldg(ptr+1),e2=__ldg(ptr+2);
    U a=__funnelshift_r(e0,e1,(pos&3)*8),b=__funnelshift_r(e1,e2,(pos&3)*8);
    if constexpr(Mode!=1) {
        // Prefix in byte lanes. In each half select up to four consecutive
        // exception bytes, interleave with low bytes and add two lookup bases.
        U result[4];
        #pragma unroll
        for(int h=0;h<2;h++){
            U lo=h?d.y:d.x;
            U m=(mask>>(4*h))&15;
            U rank=h?__popc(mask&15):0;
            U seq=__byte_perm(a,b,0x3210+rank*0x1111);
            // Scatter four bytes using one small permutation table in registers.
            U select=0;
            #pragma unroll
            for(int t=0;t<4;t++){
                select|=((lane&(1<<t))?__popc(lane&((1<<t)-1)):4u)<<(4*t);
            }
            U extra=__byte_perm(seq,0,__shfl_sync(0xffffffff,select,m));
            #pragma unroll
            for(int t=0;t<2;t++){
                U q0=q>>(16*h+8*t);
                U p0=__shfl_sync(0xffffffff,base,q0&15);
                U p1=__shfl_sync(0xffffffff,base,(q0>>4)&15);
                U diff=__byte_perm(lo,extra,t?0x7362:0x5140);
                U x=p0+diff;
                result[2*h+t]=(x&65535u)|((p1+(diff>>16))<<16);
            }
        }
        return make_uint4(result[0],result[1],result[2],result[3]);
    }
    else {
    U z[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        U v=i<2?d.x:d.y;
        U pair=0;
        #pragma unroll
        for(int j=0;j<2;j++){
            int h=2*i+j;
            U p=__shfl_sync(0xffffffff,base,(q>>(4*h))&15);
            U hi=__byte_perm(a,b,__popc(mask&((1u<<h)-1)))&255;
            U delta=((v>>((h%4)*8))&255) | ((mask&(1u<<h))?hi<<8:0);
            pair|=((p+delta)&65535u)<<(16*j);
        }
        z[i]=pair;
    }
    return make_uint4(z[0],z[1],z[2],z[3]);
    }
}
// Each normal tile stores 3 packed words per lane. Reserve a separate
// R8 stream only for tiles with at least one out-of-range weight.
template<int Mode>
__device__ __forceinline__ V recover(const V* wh,const U* wl,int tile,int lane,int total,U base){
    if constexpr(Mode==0) return __ldcg(wh+32*tile+lane);
    const U* data=reinterpret_cast<const U*>(wh)+64;
    if constexpr(Mode<=2) return delta8<Mode>(data,codes(wl,tile,lane),tile,lane,total,base);
    U index=__ldg(data+tile);
    const U* body=data+total;
    const U* src=body+(Mode==3?index:tile)*96;
    if constexpr(Mode==3){
        if(index&0x80000000u) {
            int size=reinterpret_cast<const U*>(wh)[32];
            int cold=reinterpret_cast<const U*>(wh)[33];
            return delta8<2>(body+size*96,codes(wl,tile,lane),index&0x7fffffff,lane,cold,base);
        }
    }
    if constexpr(Mode==5 || Mode==6){
        if(Mode==5 ? index!=0 : (index>>31)!=0){
            // Low bytes and masks fit in the normal tile footprint. High
            // exception bytes are indexed relative to the end of that tile.
            return delta8<2>(src,codes(wl,tile,lane),0,lane,1,base);
        }
    }
    uint2 v=__ldcg(reinterpret_cast<const uint2*>(src)+lane);
    U w=__ldcg(src+64+lane);
    if constexpr(Mode==4){
        if(index) return make_uint4(v.x,v.y,w,__ldcg(body+total*96+(index-1)*32+lane));
    }
    if constexpr(Mode==7){
        if(index>>31) return make_uint4(v.x,v.y,w,__ldcg(body+total*96+((index&0x7fffffffu)-1)*32+lane));
    }
    U mask=0x87ff87ffu,bias=Mode==3?0x37003700u:0x36403640u;
    U z=(((v.x>>11)&0x000f000fu)|((v.y>>7)&0x00f000f0u)
         |((w>>3)&0x07000700u)|((w<<1)&0x80008000u));
    V out=make_uint4((v.x&mask)+bias,(v.y&mask)+bias,(w&mask)+bias,z+bias);
    if constexpr(Mode==6 || Mode==7){
        // Repair a single exceptional element directly from the tile header.
        if(index){
            U patch=(index&65535u)<<((index>>12)&16u);
            U target=index>>17;
            if(target==lane*4)out.x^=patch;
            if(target==lane*4+1)out.y^=patch;
            if(target==lane*4+2)out.z^=patch;
            if(target==lane*4+3)out.w^=patch;
        }
    }
    return out;
}
template<int Mode,int M,int C>
__device__ __forceinline__ void decode_product(const V* a,const V* wh,const U* wl,
        const int* rows,U* out,int m,int n,int k16,int col,float4* sm) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    float4 acc[M][2*C]={};
    int total=k16*(n/16);
    U base=Mode==0?0:reinterpret_cast<const U*>(wh)[(col>=n/32)*16+(lane%16)];
    #pragma unroll 2
    for(int i=warp;i<k16;i+=2){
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
template<int Mode>
__global__ void restore(const V* wh,const U* wl,V* result,int total){
    int tile=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    U base=reinterpret_cast<const U*>(wh)[(tile>=total/2)*16+lane%16];
    result[tile*32+lane]=recover<Mode>(wh,wl,tile,lane,total,base);
}
}
extern "C" int unpack_all(cudaStream_t stream,const V* wh,const U* wl,V* result,int total,int mode){
    if(mode==1)restore<1><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==2)restore<2><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==3)restore<3><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==4)restore<4><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==5)restore<5><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==6)restore<6><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==7)restore<7><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else return -1;
    return cudaGetLastError();
}
