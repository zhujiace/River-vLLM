"""Specialize the 1..15 W4 rows branch. Select one warp-pair per high stripe."""
from pathlib import Path
p=Path(__file__).parent/'kernel'
s=(p/'few.cu').read_text().replace('#include "stripe.cuh"','#include "stripe.cuh"\n#include "nested.cuh"')
s=s.replace('template<int W,int Width,int M,int C,int B>', 'template<int W,int Width,int M,int C,int B,int Mode>')
s=s.replace('product<false,M,W,C>','decode_product<Mode,M,C>').replace(',wh,nullptr,rows',',wh,wl,reinterpret_cast<const U*>(ws),rows')
s=s[:s.index('    #define GO')]+r'''
    #define GO(D,L,M,C,B) if(m==B && w==2 && mode==1000*D+100*M+10*C+L) { \
        gemm<2,L,M,C,B,D><<<(B/16/(M*C/L)+1)*n/(16*L),64,0,stream>>>(hi,wh,lo,wl,as,ws,rows,counts,out,m,k,n); \
        return cudaGetLastError(); }
'''
for mode in [0,4,7]:
    for b in [64,128]:
        for m,c,l in [(4,1,4),(4,2,4),(2,1,2),(4,1,2)]:
            s+=f'    GO({mode},{l},{m},{c},{b})\n'
(p/'nested.cu').write_text(s+'    return -1;\n}\n')
