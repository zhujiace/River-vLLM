"""Assemble SM86 trial kernels, retaining the original accumulation order."""
from pathlib import Path
p=Path(__file__).parent/'kernel'
src=(p/'mix.cu').read_text()
head,gemm=src.split('template<int W,int Width,bool Tail,int M>')
hi,low=gemm.split('    if((t-ph)*16>=m-nh)return;')
low,wrapper=low.split('extern "C" int project4')
wrapper='extern "C" int project4'+wrapper[:wrapper.index('    #define GO')]
head=head.replace('    encode<Gated>(x,b,off,k,v.y,v.w,sb);','''    if(m-nh-(panel-ph)*16>8) encode<Gated>(x,b,off,k,v.y,v.w,sb);
    else {v.y=v.w=0; sb=0;}''')
wide=(p/'wide.cu').read_text().split('    if(t<ph){')[1].split('    if((t-ph)')[0]
hi=hi.replace('int M>','int M>').replace('scratch[2*Width','scratch[(Wide?M:1)*2*Width')
hi=hi.replace('    if(t<ph){','    if constexpr(Wide){if(t<ph){'+wide+'    } else if(t<ph){')
start='''#include "eight.cuh"
template<int W,int Width,bool Tail,int M,bool Wide>'''
middle='''    int remaining=m-nh-(t-ph)*16;
    if(remaining<=0)return;
    if(remaining<=8) {
        narrow<W,Width>(low,wl,as,ws,rows,out,m,k,n,t,col,scratch);
        return;
    }
'''
end='''    #define GO(W,C,M,B) gemm<W,C,false,M,B><<<grid,32*W,0,stream>>>(hi,wh,lo,wl,as,ws,rows,counts,out,m,k,n)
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
'''
(p/'tiny.cu').write_text(head+start+hi+middle+low+wrapper+end)
