"""Try sharing weights without decreasing the number of columns per block."""
from pathlib import Path

p = Path(__file__).parent/'kernel'
s=(p/'mix.cu').read_text()
i=s.index('    __shared__ float4 scratch')
s=s[:i]+s[i:].replace('scratch[2*Width*','scratch[2*M*Width*',1)
s=s[:s.index('        // Group')]+'''        // Skip redundant panels. Partial groups fall back to a 16-row product.
        if(t/M*M+M<=ph){
            if(t%M)return;
            product<false,M,W,Width>(high+t*(k/16)*32,wh,nullptr,
                rows+t*16,out,m,n,k/16,col,scratch);
            return;
        }
'''+s[s.index('        product<false,1,W,Width>'):]
s=s[:s.index('    #define TRY')]+'''    #define TRY(W,C,M) if(w==W && width==C && reuse==M){ GO(W,C,M); }
    TRY(2,2,2) else TRY(4,2,2) else TRY(8,2,2) else TRY(2,4,2) else TRY(4,4,2)
    else TRY(2,2,4) else TRY(4,2,4) else TRY(2,4,4) else TRY(4,4,4)
    else return -1;
    return cudaGetLastError();
}
'''
(p/'wide.cu').write_text(s)
