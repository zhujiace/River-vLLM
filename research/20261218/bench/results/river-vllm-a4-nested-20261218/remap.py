"""Map the two nibbles needed by each BF16 MMA lane to the two halves of a word."""
from pathlib import Path
p=Path(__file__).parent/'kernel'
s=(p/'nested.cuh').read_text()
i=s.index('__device__ __forceinline__ U w4_codes')
j=s.index('__device__ __forceinline__ U fma2')
s=s[:i]+s[j:]
s=s.replace('U b=0x43004300u|(x&15u)|((x&240u)<<12);','U b=0x43004300u|(x&0x000f000fu);')
s=s.replace('U q=w4_codes(wl,tile,lane)^0x88888888u;', '''int segment=(tile>>5)*16+(tile&15);
    uint2 q=__ldcg(reinterpret_cast<const uint2*>(wl)+segment*32+lane);
    int ks=((tile>>4)&1)*8;
    q.x=(q.x>>ks)^0x00880088u;
    q.y=(q.y>>ks)^0x00880088u;''')
s=s.replace('decode4(r.x>>(8*h))','decode4(r.x>>(4*h))').replace('decode4(q>>(8*h))','decode4((j?q.y:q.x)>>(4*a))')
(p/'remap.cuh').write_text(s)
s=(p/'nested.cu').read_text().replace('nested.cuh','remap.cuh')
i=s.index('template<bool Gated>')
s=s[:i]+'''// Four lanes are a single G32. Transpose within that group once per
// activation instead of reordering every weight in each BF16 CTA.
__device__ __forceinline__ U transpose_k(U x) {
    U v=0;
    U shift=(threadIdx.x&3)*8;
    #pragma unroll
    for(int k=0;k<4;k++){
        U r=__shfl_sync(0xffffffff,x,k,4)>>shift;
        v|=((r&15u)|((r&240u)<<12))<<(4*k);
    }
    return v;
}
'''+s[i:]
s=s.replace('    if(!z)s=-s;', '    first=transpose_k(first);second=transpose_k(second);\n    if(!z)s=-s;')
(p/'remap.cu').write_text(s)
