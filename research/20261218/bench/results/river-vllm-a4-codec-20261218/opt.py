from pathlib import Path
p=Path(__file__).parent
f=p/'kernel/codec.cuh'
s=f.read_text()
i=s.index('template<int Mode>\n__device__')
j=s.index('    const U* data=',i)
k=s.index('    U z[4];',j)
r=s.index('template<int Mode,int M',k)
s=s[:i]+'''template<int Mode>
__device__ __forceinline__ V delta8(const U* data,U q,int tile,int lane,int total,U base){
'''+s[j:k].replace('    U q=codes(wl,tile,lane);\n','').replace('    const U* data=reinterpret_cast<const U*>(wh)+64;\n','')+'''    if constexpr(Mode!=1) {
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
            U pattern=(0x80808080u & (0u-((lane>>3)&1))) | 0u;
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
'''.replace('            U pattern=(0x80808080u & (0u-((lane>>3)&1))) | 0u;\n','')+s[k:r]+'''// Each normal tile stores 3 packed words per lane. Reserve a separate
// R8 stream only for tiles with at least one out-of-range weight.
template<int Mode>
__device__ __forceinline__ V recover(const V* wh,const U* wl,int tile,int lane,int total,U base){
    if constexpr(Mode==0) return __ldcg(wh+32*tile+lane);
    const U* data=reinterpret_cast<const U*>(wh)+64;
    if constexpr(Mode<=2) return delta8<Mode>(data,codes(wl,tile,lane),tile,lane,total,base);
    U index=data[tile];
    const U* body=data+total;
    if(index&0x80000000u) {
        int size=reinterpret_cast<const U*>(wh)[32];
        int cold=reinterpret_cast<const U*>(wh)[33];
        return delta8<2>(body+size*96,codes(wl,tile,lane),index&0x7fffffff,lane,cold,base);
    }
    const U* src=body+index*96;
    uint2 v=__ldcg(reinterpret_cast<const uint2*>(src)+lane);
    U w=__ldcg(src+64+lane);
    U mask=0x87ff87ffu,bias=0x37003700u;
    U z=(((v.x>>11)&0x000f000fu)|((v.y>>7)&0x00f000f0u)
         |((w>>3)&0x07000700u)|((w<<1)&0x80008000u));
    return make_uint4((v.x&mask)+bias,(v.y&mask)+bias,(w&mask)+bias,z+bias);
}
'''+s[r:]
s=s.replace('    else return -1;', '''    else if(mode==2)restore<2><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==3)restore<3><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else return -1;''')
f.write_text(s)
f=p/'make.py'
s=f.read_text().replace('    return -1;', '''    GO(2,4,4,2)
    GO(2,4,4,1)
    GO(2,4,8,1)
    GO(2,2,2,1)
    GO(3,4,4,2)
    GO(3,4,4,1)
    GO(3,4,8,1)
    GO(3,2,2,1)
    return -1;''')
f.write_text(s)
