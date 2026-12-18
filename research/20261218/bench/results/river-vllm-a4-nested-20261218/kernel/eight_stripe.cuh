// Flip the two operands of IMMA. One CTA owns 8 rows x (16*C) columns.
// Low activations are packed exactly as before, with the second row half unused.
template<int W,int C>
__device__ __forceinline__ void narrow(const V* low,const U* wl,const float* as,const H* ws,
                     const int* rows,U* out,int m,int k,int n,int t,int col,float4* scratch) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
    float4 accum[C]={};
    const int tiles=k/32;
    #pragma unroll 2
    for(int g=warp;g<tiles;g+=W){
        int i=t*tiles+g;
        V a=low[i*32+lane];
        float2 ab=reinterpret_cast<const float2*>(as)[i*8+h];
        #pragma unroll
        for(int u=0;u<C;u++){
            uint2 w=reinterpret_cast<const uint2*>(wl)[((col/16*tiles+g)*16+col%16+u)*32+lane];
            int4 d;
            asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                "{%0,%1,%2,%3},{%4,%5,%4,%5},{%6,%7},{0,0,0,0};"
                :"=r"(d.x),"=r"(d.y),"=r"(d.z),"=r"(d.w)
                :"r"(w.x),"r"(w.y),"r"(a.x),"r"(a.z));
            int ci=(col/16*(k/128)+g/4)*256+(col%16+u)*16+r;
            float sa=__bfloat162float(ws[ci]),sb=__bfloat162float(ws[ci+8]);
            float4 &z=accum[u];
            z.x+=d.x*(ab.x*sa); z.y+=d.y*(ab.y*sa);
            z.z+=d.z*(ab.x*sb); z.w+=d.w*(ab.y*sb);
        }
    }
    #pragma unroll
    for(int j=0;j<C;j++)
        if(warp)scratch[(j*(W-1)+warp-1)*32+lane]=accum[j];
    __syncthreads();
    if(warp)return;
    int a=rows[t*16+2*h],b=rows[t*16+2*h+1];
    H* dst=reinterpret_cast<H*>(out);
    #pragma unroll
    for(int j=0;j<C;j++){
        float4 z=accum[j];
        #pragma unroll
        for(int w=0;w<W-1;++w){
            float4 f=scratch[(j*(W-1)+w)*32+lane];
            z.x+=f.x;z.y+=f.y;z.z+=f.z;z.w+=f.w;
        }
        int c=(col+j)*16+r;
        if(unsigned(a)<unsigned(m)){dst[a*n+c]=__float2bfloat16(z.x);dst[a*n+c+8]=__float2bfloat16(z.z);}
        if(unsigned(b)<unsigned(m)){dst[b*n+c]=__float2bfloat16(z.y);dst[b*n+c+8]=__float2bfloat16(z.w);}
    }
}
