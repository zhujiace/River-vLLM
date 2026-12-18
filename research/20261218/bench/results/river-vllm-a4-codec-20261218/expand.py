from pathlib import Path
f=Path(__file__).with_name('bench.py')
s=f.read_text().replace('def r8(layer,op,codes):','def r8(layer,op,codes,mode):')
s=s.replace("    high=(delta>>8).astype('u1')",'''    pieces=[]
    if mode==3:
        mag=(bits&32767).reshape(-1,256)
        cold=((mag<0x3700)|(mag>=0x3f00)).any(1)
        delta=delta.reshape(-1,256)[cold].ravel()
        idx=np.where(cold,(cold.cumsum()-1)|0x80000000,(~cold).cumsum()-1).astype('u4')
        lut[32:34]=[(~cold).sum(),cold.sum()]
        x=(bits.reshape(-1,256)[~cold]-0x3700).view('u4').reshape(-1,32,4)
        z=x[:,:,3]
        x[:,:,0]|=(z&0x000f000f)<<11
        x[:,:,1]|=(z&0x00f000f0)<<7
        x[:,:,2]|=((z&0x07000700)<<3)|((z&0x80008000)>>1)
        hot=np.concatenate([x[:,:,:2].reshape(-1,64),x[:,:,2]],1)
        pieces=[idx.view('u1'),hot.view('u1').ravel()]
        print("cold",int(cold.sum()),"of",len(cold))
    high=(delta>>8).astype('u1')''')
s=s.replace("lut.view('u1'),delta.astype", "lut.view('u1'),*pieces,delta.astype").replace("data=r8(layer,op,codes)","data=r8(layer,op,codes,mode)")
s=s.replace('424,414,814,212,1424,1414,1814,1212','414,1414,2414,2424,2814,2212,3414,3424,3814,3212')
f.write_text(s)
