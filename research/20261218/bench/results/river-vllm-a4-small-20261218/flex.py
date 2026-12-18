"""Map each virtual tile to the best of several high and low shapes with no CPU sync."""
from generate import p,head,low,middle,wrapper
s=(p/'share.cuh').read_text().replace('#pragma unroll 3','#pragma unroll 4')
(p/'load.cuh').write_text(s)
src=head.replace('share.cuh','load.cuh')+'''#include "eight.cuh"
template<int W,int Width,int M,int C,int B>
__global__ void gemm(const V*high,const V*wh,const V *low,const U *wl,
                     const float *as,const H *ws,const int *rows,const int *counts,U*out,int m,int k,int n){
    static_assert(M*C>=Width && (M*C)%Width==0);
    constexpr int stride=M*C/Width;
    __shared__ float4 scratch[2*M*C*(W-1)*32];
    constexpr int panels=B/16+1;
    int t=blockIdx.x%panels,col=blockIdx.x/panels*Width;
    int nh=counts[0], ph=(nh+15)/16;
    if(t<ph){
        int first=t/M*M;
        if(first+M<=ph){
            if(t%stride)return;
            product<false,M,W,C>(high+first*(k/16)*32,wh,nullptr,rows+first*16,
                                  out,m,n,k/16,col+(t%M/stride)*C,scratch);
        } else {
            product<false,1,W,Width>(high+t*(k/16)*32,wh,nullptr,rows+t*16,
                                     out,m,n,k/16,col,scratch);
        }
        return;
    }
'''+middle+low.replace('if constexpr(!Tail)','')+wrapper.replace('int reuse=width/10; width%=10;', 'int mode=width; width=mode%10;')
src+='''
    #define GO(W,L,M,C,B) if(m==B && w==W && mode==100*M+10*C+L) { \\
        gemm<W,L,M,C,B><<<grid,32*W,0,stream>>>(hi,wh,lo,wl,as,ws,rows,counts,out,m,k,n); \\
        return cudaGetLastError(); }
'''
for b,warps in [(64,[2,4,8]),(128,[2,4])]:
    for w in warps:
        for c,m in [(1,2),(2,2),(1,4),(2,4),(4,2),(1,8),(2,8)]:
            for l in [2,4]:
                if m*c<l or m*c*(w-1)>48 or m*16>b or (m*c>4 and b==64 and l==2):continue
                src+=f"    GO({w},{l},{m},{c},{b})\n"
src+='    return -1;\n}\n'
(p/'flex.cu').write_text(src)
