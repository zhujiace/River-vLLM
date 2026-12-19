// One ring per next BF16 layer (0..15), one final-result ring (16),
// and one ring per first W4A4 layer (17..31). All cursors live on the GPU.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
using H=__nv_bfloat16;
using V=uint4;
using L=int64_t;

struct State {
    int *ctrl, *head, *tail, *queue, *stamp, *gen, *depth, *chosen, *take, *table, *view, *len;
    L *pos,*slots,*input,*tokens,*time;
    V *x,*r,*last,*hidden,*res,*before;
    int *initial,*launch,*kinds,*born;
};
enum { P, B, LIMIT, MIN_H, MIN_L, WAIT, POLICY, TICK, FINISHED, N, NEW, ACTIVE,
       START, DEPTH, CARRIED, TOTAL, PEAK, HOLD, FLUSH, FAIL, AUDIT, FIRST, SUBMIT, ISSUED, DRAIN, EMIT, KICK, PAD };
__device__ inline L clockns() { L result; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(result)); return result; }
__device__ inline int size(const State& s,int i){return s.tail[i]-s.head[i];}
__device__ inline int index(const State& s,int i,int t){return i*s.ctrl[P]+t%s.ctrl[P];}
__device__ inline int age(const State& s,int i){
    if(!size(s,i))return -1;
    int at=index(s,i,s.head[i]);
    bool absolute=i>0 && (s.ctrl[POLICY]==6 || s.ctrl[POLICY]==7);
    return s.ctrl[TICK]-(absolute?s.born[s.queue[at]]:s.stamp[at]);
}
__device__ inline void append(const State& s,int i,int off,int row){
    int id=index(s,i,s.tail[i]+off);s.queue[id]=row;s.stamp[id]=s.ctrl[TICK];
}
__device__ inline int shape(int n,int b){
    if(n==0)return 5;
    if(n==b)return 0;
    if(n<=16)return 1;
    if(b>=256){
        if(n<=64)return 2;
        if(n<=128)return 3;
        return n<=(b==256?192:256)?4:0;
    }
    if(n<=32)return 2;
    if(b==64)return n<=48?3:0;
    return n<=64?3:n<=96?4:0;
}
__global__ void plan(State *state,int job,cudaGraphConditionalHandle h,const cudaGraphConditionalHandle* arms){
    State s=*state;
    int *c=s.ctrl,b=c[B],tick=c[TICK],i=job;
    if(threadIdx.x)return;
    if(job==0 || job==-2){
        ++tick;c[TICK]=tick;c[ACTIVE]=0;
        if(tick==1)s.time[c[P]*c[LIMIT]]=clockns();
        c[FLUSH]=(c[FINISHED]+b>=c[P]) || (tick>1 && c[CARRIED]==0);
        c[KICK]=-1;
        if(c[POLICY]>=8 && c[FLUSH] && c[FINISHED]+b<c[P]){
            // Release just one queued cohort, not all fifteen depth queues.
            int best=0,idx=0;
            for(int j=0;j<16;j++){
                int count=size(s,j);
                if(count>=best){best=count;idx=j;}
            }
            int tail=0;
            for(int j=16;j<32;j++)tail+=size(s,j);
            c[FLUSH]=0;
            c[KICK]=tail>=best?16:idx;
        }
        c[CARRIED]=0;
        c[EMIT]=1;
        if(c[POLICY]==5 && (tick%c[WAIT]==0))c[FLUSH]=1;
    }
    int n=0,enter=0;
    if(job==-2){ // direct control graphs always have exactly B participants
        c[N]=b;c[NEW]=b;c[ACTIVE]=0;
        return;
    }else if(job<16){
        int k=size(s,i);
        int minrows=i==0 ? c[SUBMIT] : c[MIN_H];
        if(c[POLICY]==9 && i>=7)minrows=min(minrows,b/2);
        if(c[POLICY]==4){
            // One logical decode step for the entire resident set. Drain each
            // partial high queue once, after upstream producers are exhausted.
            if(!i){
                if(c[ISSUED]<c[TOTAL]/c[P]*c[P]+c[P])n=min(k,c[SUBMIT]);
                c[ISSUED]+=n;
                c[DRAIN]=(c[ISSUED]%c[P]==0);
            }else{
                if(k>=minrows || c[DRAIN])n=min(k,b);
                if(n<k)c[DRAIN]=0;
            }
        }else if(k>=minrows || c[KICK]==i || c[FLUSH] || age(s,i)>=c[WAIT]) n=min(k,i?b:c[SUBMIT]);
        if(n && n<minrows)c[HOLD]++;
        enter=n;
    }else if(job==32){ // reserve one homogeneous tail. Leave the rest resident.
        int sum=0,oldest=-1,old=-1,maxq=0,winner=0;
        for(int j=17;j<=31;j++){
            s.take[j]=0;
            int count=size(s,j);sum+=count;
            int a=age(s,j);
            if(a>oldest){oldest=a;old=j;}
            if(count>maxq){maxq=count;winner=j;}
        }
        int pending=sum+size(s,16);
        c[PEAK]=max(c[PEAK],sum);
        bool forced=oldest>=c[WAIT] || c[FLUSH] || size(s,16)>0;
        int need=c[MIN_L];
        int mode=c[POLICY];
        int remaining=b;
        if(mode>=4){
            if(mode==4)forced=c[DRAIN];
            else forced=oldest>=c[WAIT] || c[FLUSH] || c[KICK]==16;
            if(!forced && pending<need)c[EMIT]=0;
            if(mode==7 && old!=-1)winner=old;
            mode=(mode==7?1:3);
        }
        if(mode==2){ // exact exit depth
            if(maxq>=need || forced){
                int j=forced && old!=-1 ? old : winner;
                if(j)s.take[j]=min(size(s,j),remaining);
            }
        }else if(pending>=need || forced){
            int pivot=forced?old:(mode==0?17:winner);
            if(mode==3 && !forced){
                // Prefer the shortest span containing a full cohort.
                int span=32;
                for(int j=17;j<32;j++){
                    int k=0;
                    for(int l=j;l<32;l++){
                        k+=size(s,l);
                        if(k>=b){
                            if(l-j<span){span=l-j;pivot=j;}
                            break;
                        }
                    }
                }
            }
            if(pivot<17)pivot=17;
            for(int j=pivot;j<32 && remaining;j++){
                int m=min(remaining,size(s,j));s.take[j]=m;remaining-=m;
            }
            for(int j=pivot-1;j>=17 && remaining;j--){
                int m=min(remaining,size(s,j));s.take[j]=m;remaining-=m;
            }
        }
        // All starts are known. Publish all W4A4 switches from a single node.
        // The low half of take[] is scratch for the running active counts.
        int count=0;
        bool uniform=c[PAD]==1 || c[PAD]==3;
        for(int slot=0;slot<16;slot++){
            int j=slot<15 ? slot+17 : 16;
            if(j==16) s.take[j]=c[EMIT]?min(b-count,size(s,16)):0;
            else s.head[j]+=s.take[j]; // the data remain resident until the next tick
            count+=s.take[j];
            s.take[slot]=count;
            c[CARRIED]+=count;
            if(c[AUDIT])s.launch[(tick-1)*33+j]=count;
            cudaGraphSetConditional(arms[slot],(uniform && count)?0:shape(count,b));
        }
        c[N]=count;
        c[NEW]=s.take[16];
        return;
    }
    c[N]=n;c[NEW]=enter;c[CARRIED]+=n;
    if(c[AUDIT]) s.launch[(tick-1)*33+job]=n;
    bool uniform=c[PAD]==1 || (c[PAD]==2 && job<16) || (c[PAD]==3 && job>=16);
    cudaGraphSetConditional(h,(uniform && n)?0:shape(n,b));
}
__global__ void load(State *state,int job,int cap){
    State s=*state;
    int lane=threadIdx.x,j=blockIdx.x;
    int *c=s.ctrl,n=job>16?s.take[job-17]:c[N];
    int start=n-(job>16?s.take[job]:c[NEW]);
    if(j<start)return;
    if(j>=n){
        if(lane==0){s.slots[j]=-1;s.pos[j]=0;s.len[j]=0;s.input[j]=0;s.chosen[j]=-1;}
        return;
    }
    int ix=index(s,job,s.head[job]-(job>16?s.take[job]:0)+j-start),id=s.queue[ix],step=s.gen[id];
    if(lane==0){
        int pos=s.initial[id]+step;
        s.chosen[j]=id;
        if(job==0)s.born[id]=c[TICK];
        s.input[j]=s.tokens[id*(c[LIMIT]+1)+step];
        s.pos[j]=pos;s.len[j]=pos+1;
        s.slots[j]=16L*s.table[id*64+(pos/16)]+pos%16;
        if(c[AUDIT] && job>16){
            int dt=c[TICK]-s.stamp[ix];
            s.kinds[id*c[LIMIT]+step]=dt;
        }
    }
    if(lane<64)s.view[j*64+lane]=s.table[id*64+lane];
    if(job==0)return;
    for(int off=lane;off<256;off+=blockDim.x){
        s.x[j*256+off]=s.hidden[id*256+off];
        s.r[j*256+off]=s.res[id*256+off];
        if(job<16)s.last[j*256+off]=s.before[id*256+off];
    }
}
__global__ void store(State *state,const V* x,const V *res,const V* normalized){
    State s=*state;
    int j=blockIdx.x;
    if(j>=s.ctrl[N])return;
    int id=s.chosen[j];
    for(int k=threadIdx.x;k<256;k+=blockDim.x){
        s.hidden[id*256+k]=x[j*256+k];
        s.res[id*256+k]=res[j*256+k];
        if(normalized)s.before[id*256+k]=normalized[j*256+k];
    }
}
__global__ void route(State *state,int i,const H* scores,float threshold){
    State s=*state;
    int *c=s.ctrl,n=c[N],lane=threadIdx.x;
    int passed=0;
    // The batch count must stay invariant until all lanes finish publishing.
    if(i<16){
        for(int j=lane;j<(n+31)/32*32;j+=32){
            bool hit=j<n && i<15 && __bfloat162float(scores[j])>threshold;
            unsigned bits=__ballot_sync(0xffffffff,hit);
            int rank=passed+__popc(bits&((1u<<lane)-1));
            if(j<n){
                int id=s.chosen[j], d=i+1;
                if(hit || d==16)s.depth[id*c[LIMIT]+s.gen[id]]=d;
                append(s,hit ? d+16 : d, hit ? rank : j-rank,id);
            }
            passed+=__popc(bits);
        }
    }
    __syncwarp();
    if(!lane){
        s.head[i]+=c[NEW];
        if(i<16){
            s.tail[i+1]+=n-passed;
            if(passed)s.tail[i+17]+=passed;
        }else c[ACTIVE]=n;
    }
}
__global__ void output(State *state,const L* ids,const L *depth,int control){
    State s=*state;
    int *c=s.ctrl,n=c[N],lane=threadIdx.x;
    int more=0, count=c[LIMIT];
    L now=clockns();
    for(int j=lane;j<(n+31)/32*32;j+=32){
        int id=j<n?s.chosen[j]:0;
        int step=s.gen[id];
        bool cont=j<n && step+1<count;
        unsigned mask=__ballot_sync(0xffffffff,cont);
        if(j<n){
            int idx=id*count+step;
            if(control)s.depth[idx]=(int)depth[0];
            s.tokens[id*(count+1)+step+1]=ids[j];
            s.time[idx]=now;
            s.gen[id]=step+1;
            if(cont)append(s,0,more+__popc(mask&((1u<<lane)-1)),id);
        }
        more+=__popc(mask);
    }
    __syncwarp();
    if(!lane){
        s.head[control?0:16]+=c[NEW];
        s.tail[0]+=more;
        c[FINISHED]+=n-more;
        c[TOTAL]+=n;
    }
}

extern "C" int run(cudaStream_t stream,State *s,int op,int idx,int n,uint64_t handle,
                   const void *x,const void *y,const void *z,float tau){
    switch(op){
    case 0: plan<<<1,1,0,stream>>>(s,idx,handle,(const cudaGraphConditionalHandle*)x);break;
    case 1: load<<<n,128,0,stream>>>(s,idx,n);break;
    case 2: store<<<n,128,0,stream>>>(s,(const V*)x,(const V*)y,(const V*)z);break;
    case 3: route<<<1,32,0,stream>>>(s,idx,(const H*)x,tau);break;
    case 4: output<<<1,32,0,stream>>>(s,(const L*)x,(const L*)y,idx);break;
    }
    return cudaGetLastError();
}
