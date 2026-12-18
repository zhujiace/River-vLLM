"""For 1..15 low rows the number of high panels is always B/16."""
from pathlib import Path
p=Path(__file__).parent/'kernel'
s=(p/'stripe.cu').read_text()
s=s.replace('int nh=Tail?0:counts[0], ph=(nh+15)/16;', 'int nh=counts[0], ph=m/16;')
s=s.replace('    if((panel-ph)*16 >= m-nh)return;', '')
i=s.index('    constexpr int panels=')
j=s.index('        narrow<W,Width>')
s=s[:i]+'''    constexpr int panels=B/16/stride+1;
    int section=blockIdx.x%panels,col=blockIdx.x/panels*Width;
    if(section<panels-1){
        int first=(section*stride)/M*M;
        product<false,M,W,C>(high+first*(k/16)*32,wh,nullptr,rows+first*16,
                              out,B,n,k/16,col+(section*stride%M/stride)*C,scratch);
        return;
    }
    constexpr int t=B/16;
    if(counts[1]<=8) {
'''+s[j:]
s=s.replace('int grid=panels*n/(16*width);','').replace('<<<grid,32*W,0,stream>>>','<<<(B/16/(M*C/L)+1)*n/(16*L),32*W,0,stream>>>')
s=s.replace('static_assert(M*C>=Width','static_assert(C<=Width && M*C>=Width')
s=s.replace('    GO(2,2,2,4,128)','').replace('    GO(4,2,2,4,128)','')
(p/'few.cu').write_text(s)
