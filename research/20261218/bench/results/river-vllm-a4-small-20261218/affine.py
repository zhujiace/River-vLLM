"""Generate a true one-dot G32 variant with precomputed column sums."""
from generate import p,src,start,hi,wrapper,end
s=src[:src.index('__device__ __forceinline__ int4 imul')]
s=s[:s.index('    first=second=0;')]+'''    first=0;
    second=8-z;
    #pragma unroll
    for(int i=0;i<8;i++){
        int q=__float2int_rd(__fdiv_rn(vals[i],s)+0.5f);
        first|=((min(15,max(0,q+z))-8)&15)<<(4*i);
    }
}

'''+s[s.index('template<bool Tail,bool Gated>'):]
s=s.replace('    low[warp*32+lane]=v;','''    reinterpret_cast<uint2*>(low)[warp*32+lane]=make_uint2(v.x,v.y);
    int* offsets=reinterpret_cast<int*>(scales+(m+16)*k/32);
    if(!(lane%4)){
        offsets[warp*16+r]=int(v.z);
        offsets[warp*16+r+8]=int(v.w);
    }''')
s+='''__device__ __forceinline__ int4 imul32(uint2 a,U w){
    int4 d;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
        :"=r"(d.x),"=r"(d.y),"=r"(d.z),"=r"(d.w)
        :"r"(a.x),"r"(a.y),"r"(w));
    return d;
}
'''
s+=start.split('\n',1)[1]+hi
s+=src[src.index('    if((t-ph)*16>=m-nh)return;'):src.index('extern "C" int project4')]
s=s.replace('        V a=low[i*32+lane];','''        uint2 a=reinterpret_cast<const uint2*>(low)[i*32+lane];
        const int* offsets=reinterpret_cast<const int*>(as+(m+16)*k/32);
        int za=offsets[i*16+r],zb=offsets[i*16+r+8];''')
s=s.replace('int4 val=imul(a,j?b.y:b.x);','int4 val=imul32(a,j?b.y:b.x);')
s=s.replace('                float4 &z=accum','''                const short *sums=reinterpret_cast<const short*>(ws+(k/128)*n);
                short2 sum=*reinterpret_cast<const short2*>(sums+g*n+ci);
                val.x+=za*sum.x; val.y+=za*sum.y;
                val.z+=zb*sum.x; val.w+=zb*sum.y;
                float4 &z=accum''')
(p/'affine.cu').write_text(s+wrapper+end)
