"""Specialize 1..15 BF16 rows while preserving original K-stripe ordering."""
from pathlib import Path
p=Path(__file__).parent/'kernel'
s=(p/'stripe.cu').read_text()
s=s.replace('int nh=Tail?0:counts[0], ph=(nh+15)/16;', 'int nh=counts[0], ph=1;')
s=s.replace('    if((panel-ph)*16 >= m-nh)return;', '')
s=s[:s.index('    static_assert(M*C')] + '''    __shared__ float4 scratch[2*Width*(W-1)*32];
    constexpr int panels=B/16+1;
    int t=blockIdx.x%panels,col=blockIdx.x/panels*Width;
    if(t==0){
        product<false,1,W,Width>(high,wh,nullptr,rows,out,B,n,k/16,col,scratch);
        return;
    }
    if(t==B/16 && counts[0]>=8) {
''' + s[s.index('        narrow<W,Width>'):]
s=s[:s.index('    GO(2,2,2,1,64)')]
for b,warps in [(64,[2,4,8]),(128,[2,4])]:
    for w in warps:
        for l in [1,2,4]:
            s+=f"    GO({w},{l},1,{l},{b})\n"
s+='    return -1;\n}\n'
(p/'late.cu').write_text(s)
