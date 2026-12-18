"""Specialize the archived striped kernel. Preserve IMMA, gather, and reduction order."""
from pathlib import Path
p=Path(__file__).parent/'kernel'
s=(p/'stripe.cu').read_text().replace('#include "stripe.cuh"','#include "stripe.cuh"\n#include "codec.cuh"')
s=s.replace('template<int W,int Width,int M,int C,int B>','template<int W,int Width,int M,int C,int Mode>')
s=s.replace('constexpr int panels=B/16+1;', 'int panels=m/16+1;')
s=s.replace('product<false,M,W,C>','decode_product<Mode,M,C>').replace('product<false,1,W,Width>', 'decode_product<Mode,1,Width>').replace(',wh,nullptr,rows',',wh,wl,rows')
s=s[:s.index('    #define GO')]+r'''
    #define GO(D,L,M,C) if(w==2 && mode==1000*D+100*M+10*C+L) { \
        gemm<2,L,M,C,D><<<grid,64,0,stream>>>(hi,wh,lo,wl,as,ws,rows,counts,out,m,k,n); \
        return cudaGetLastError(); }
    GO(0,4,4,2)
    GO(0,4,4,1)
    GO(0,4,8,1)
    GO(0,2,2,1)
    GO(1,4,4,2)
    GO(1,4,4,1)
    GO(1,4,8,1)
    GO(1,2,2,1)
    GO(2,4,4,2)
    GO(2,4,4,1)
    GO(2,4,8,1)
    GO(2,2,2,1)
    GO(3,4,4,2)
    GO(3,4,4,1)
    GO(3,4,8,1)
    GO(3,2,2,1)
    GO(4,4,4,2)
    GO(4,4,4,1)
    GO(4,2,2,1)
    GO(4,4,2,2)
    GO(5,4,4,2)
    GO(5,4,4,1)
    GO(5,2,2,1)
    GO(5,4,2,2)
    return -1;
}
'''
(p/'joint.cu').write_text(s)
