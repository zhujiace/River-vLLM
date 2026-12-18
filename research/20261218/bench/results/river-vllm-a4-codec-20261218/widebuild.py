"""Extend compact BF16 control to other projections without changing reductions."""
from pathlib import Path
p=Path(__file__).parent/'kernel'
f=(p/'codec.cuh').read_text()
i=f.index('template<int Mode,int M,int C>')
j=f.index('template<int Mode>\n__global__ void restore',i)
fn=f[i:j].replace('template<int Mode,int M,int C>', 'template<int Mode,int M,int C,int W>').replace('decode_product','extended_product')
fn=fn.replace('i+=2','i+=W').replace('sm[j*32+lane]', 'sm[(j*(W-1)+warp-1)*32+lane]')
fn=fn[:fn.index(',v=sm[')]+''';
        #pragma unroll
        for(int h=0;h<W-1;h++){
            float4 v=sm[(j*(W-1)+h)*32+lane];
            sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
        }
'''+fn[fn.index('        int i=16*'):]
s=(p/'few.cu').read_text().replace('#include "stripe.cuh"','#include "stripe.cuh"\n#include "codec.cuh"\nnamespace {\n'+fn+'\n}')
s=s.replace('product<false,M,W,C>', 'extended_product<7,M,C,W>').replace(',wh,nullptr,rows',',wh,wl,rows')
s=s[:s.index('    GO(2,2,2,1,64)')]
for b,w in [(64,4),(64,8),(128,4)]:
    for m,c,l in [(2,1,2),(4,1,2),(4,1,4),(2,2,2),(2,2,4)]:
        if w==8 and m*c>4:continue
        s+=f'    GO({w},{l},{m},{c},{b})\n'
(p/'extend.cu').write_text(s+'    return -1;\n}\n')
