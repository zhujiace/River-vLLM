#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

// Stable high and low ranks for the whole batch, then publish the 3-way graph decision.
template<int B>
__global__ void route(const __nv_bfloat16* scores,const int64_t* slots,int* depths,
                      int* rows,int* counts,float threshold,int depth,cudaGraphConditionalHandle handle){
    constexpr int chunks=B/32;
    unsigned mask[chunks];
    int lane=threadIdx.x;
    int total=0,passed=0;
    #pragma unroll
    for(int j=0;j<chunks;j++){
        int i=lane+j*32;
        bool valid=slots[i]>=0;
        int d=depth==1?16:depths[i];
        if(d==16 && __bfloat162float(scores[i])>threshold)d=depth;
        if(!valid)d=0;
        depths[i]=d;
        mask[j]=__ballot_sync(0xffffffff,d==16);
        total+=__popc(mask[j]);
        passed+=__popc(__ballot_sync(0xffffffff,valid && d!=16));
    }
    int offset=(total+15)&~15, high=0;
    #pragma unroll
    for(int j=0;j<chunks;j++){
        int i=lane+j*32;
        int rank=high+__popc(mask[j]&((1u<<lane)-1));
        rows[(mask[j]>>lane)&1 ? rank : offset+i-rank]=i;
        high+=__popc(mask[j]);
    }
    if(total+lane<offset)rows[total+lane]=-1;
    if(lane+offset-total<32)rows[offset+B-total+lane]=-1;
    if(!lane){
        counts[0]=total;
        counts[1]=B-total;
        cudaGraphSetConditional(handle,total==0?2:passed==0?0:B-total<16?3:total<16?4:1);
    }
}
extern "C" int launch_route(cudaStream_t stream,const __nv_bfloat16* scores,const int64_t* slots,
                         int* depths,int* rows,int* counts,float threshold,int depth,
                         cudaGraphConditionalHandle handle,int b){
    if(b==64)route<64><<<1,32,0,stream>>>(scores,slots,depths,rows,counts,threshold,depth,handle);
    else if(b==128)route<128><<<1,32,0,stream>>>(scores,slots,depths,rows,counts,threshold,depth,handle);
    else return -1;
    return cudaGetLastError();
}
