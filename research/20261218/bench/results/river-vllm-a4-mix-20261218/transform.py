"""Generate mixed kernels from the frozen 0.80 implementation."""
from pathlib import Path

kernel = Path(__file__).parent / 'kernel'
src = (kernel/'hetero.cu').read_text()
start = src.rindex('        #pragma unroll 4\n        for (int i = warp;')
stop = src.index('    }\n    #pragma unroll',start)
assert "static_assert(M == 1)" in src[start:stop]
src=src[:start]+'''        #pragma unroll 3
        for (int i = warp; i < k16; i += Warps) {
            V act[M];
            #pragma unroll
            for (int p=0; p<M; ++p)
                act[p] = a[(p*k16+i)*32+lane];
            #pragma unroll
            for (int u=0; u<Width; ++u) {
                V b = __ldcg(w + (i + u*k16)*32);
                #pragma unroll
                for (int p=0; p<M; ++p) {
                    mma(acc[p][2*u], act[p], b.x, b.y);
                    mma(acc[p][2*u+1], act[p], b.z, b.w);
                }
            }
        }
'''+src[stop:]
(kernel/'share.cuh').write_text(src)
src=(kernel/'a4.cu').read_text().replace('"hetero.cu"','"share.cuh"')
src=src.replace('int Width,bool Tail>', 'int Width,bool Tail,int M>')
src=src.replace('        product<false,1,W,Width>', '''        // Group M adjacent row panels. Each CTA now produces Width/M column
        // tiles for all M panels. Leave a short final group in the original layout.
        if constexpr (M>1) {
            int first=t/M*M;
            if (first+M<=ph) {
                product<false,M,W,Width/M>(high+first*(k/16)*32,wh,nullptr,
                    rows+first*16,out,m,n,k/16,col+(t%M)*(Width/M),scratch);
                return;
            }
        }
        product<false,1,W,Width>''')
src=src[:src.index('    #define GO')]+'''    #define GO(W,C,M) gemm<W,C,false,M><<<grid,32*W,0,stream>>>(hi,wh,lo,wl,as,ws,rows,counts,out,m,k,n)
    #define TRY(W,C) if(w==W && width==C){ if(reuse==2)GO(W,C,2); else if constexpr(C==4){ GO(W,4,4); } else return -1; }
    TRY(2,2) else TRY(4,2) else TRY(8,2) else TRY(2,4) else TRY(4,4)
    else return -1;
    return cudaGetLastError();
}
'''
src=src.replace('int panels=(m+15)/16+(!tail);','int reuse=width/10; width%=10; if(tail)return -1;\n    int panels=(m+15)/16+(!tail);')
(kernel/'mix.cu').write_text(src)
