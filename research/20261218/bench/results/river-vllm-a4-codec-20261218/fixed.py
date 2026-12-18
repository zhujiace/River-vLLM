from pathlib import Path
root=Path(__file__).parent
f=root/'kernel/codec.cuh'
s=f.read_text()
s=s.replace('    U z[4];','    else {\n    U z[4];').replace('z[2],z[3]);','z[2],z[3]);\n    }')
i=s.index('    U index=data[tile];')
j=s.index('    uint2 v=__ldcg',i)
s=s[:i]+'''    U index=__ldg(data+tile);
    const U* body=data+total;
    const U* src=body+(Mode==3?index:tile)*96;
    if constexpr(Mode==3){
        if(index&0x80000000u) {
            int size=reinterpret_cast<const U*>(wh)[32];
            int cold=reinterpret_cast<const U*>(wh)[33];
            return delta8<2>(body+size*96,codes(wl,tile,lane),index&0x7fffffff,lane,cold,base);
        }
    }
    if constexpr(Mode==5){
        if(index){
            // Low bytes and masks fit in the normal tile footprint. High
            // exception bytes are indexed relative to the end of that tile.
            return delta8<2>(src,codes(wl,tile,lane),0,lane,1,base);
        }
    }
'''+s[j:]
s=s.replace('    U mask=0x87ff87ffu,bias=0x37003700u;', '''    if constexpr(Mode==4){
        if(index) return make_uint4(v.x,v.y,w,__ldcg(body+total*96+(index-1)*32+lane));
    }
    U mask=0x87ff87ffu,bias=Mode==3?0x37003700u:0x36403640u;''')
s=s.replace('    else return -1;', '''    else if(mode==4)restore<4><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==5)restore<5><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else return -1;''')
s=s.replace('    #pragma unroll 2\n    for(int i=warp;', '    #pragma unroll 4\n    for(int i=warp;')
f.write_text(s)
f=root/'bench.py'
s=f.read_text().replace('    if mode==3:', '''    if mode in (4,5):
        mag=(bits&32767).reshape(-1,256)
        cold=((mag<0x3640)|(mag>=0x3e40)).any(1)
        idx=(cold.cumsum()*cold).astype('u4')
        flat=bits.reshape(-1,256)
        x=(flat-0x3640).view('u4').reshape(-1,32,4)
        z=x[:,:,3]
        x[:,:,0]|=(z&0x000f000f)<<11
        x[:,:,1]|=(z&0x00f000f0)<<7
        x[:,:,2]|=((z&0x07000700)<<3)|((z&0x80008000)>>1)
        hot=np.concatenate([x[:,:,:2].reshape(-1,64),x[:,:,2]],1)
        print('cold',int(cold.sum()),'of',len(cold))
        if mode==4:
            raw=flat[cold].view('u4').reshape(-1,32,4)
            hot[cold,:64]=raw[:,:,:2].reshape(-1,64)
            hot[cold,64:]=raw[:,:,2]
            tail=raw[:,:,3].copy().view('u1').ravel()
        else:
            d=delta.reshape(-1,256)[cold]
            high=(d>>8).astype('u1')
            flags=(high!=0).reshape(-1,32)
            head=np.zeros((len(flags),2),dtype='u4')
            head[:,0]=np.packbits(flags,axis=1,bitorder='little').view('u4').ravel()
            head[1:,1]=flags.sum(1,dtype='u4').cumsum(dtype='u4')[:-1]
            head[:,1]+=np.repeat((len(idx)-np.flatnonzero(cold))*384-320,8).astype('u4')
            hot[cold,:64]=d.astype('u1').view('u4')
            hot[cold,64:80]=head.reshape(-1,16)
            hot[cold,80:]=0
            tail=np.concatenate([high[high!=0],np.zeros(128,'u1')])
        return device(np.concatenate([lut.view('u1'),idx.view('u1'),hot.view('u1').ravel(),tail]))
    if mode==3:''')
s=s.replace('414,1414,2414,2424,2814,2212,3414,3424,3814,3212','414,424,4414,4424,4212,4224,5414,5424,5212,5224')
f.write_text(s)
f=root/'make.py'
s=f.read_text().replace('    return -1;', '''    GO(4,4,4,2)
    GO(4,4,4,1)
    GO(4,2,2,1)
    GO(4,4,2,2)
    GO(5,4,4,2)
    GO(5,4,4,1)
    GO(5,2,2,1)
    GO(5,4,2,2)
    return -1;''')
f.write_text(s)
