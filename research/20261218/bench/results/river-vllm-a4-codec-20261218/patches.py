from pathlib import Path
root=Path(__file__).parent
f=root/'kernel/codec.cuh'
s=f.read_text().replace('if constexpr(Mode==5){\n        if(index){','if constexpr(Mode==5 || Mode==6){\n        if(Mode==5 ? index!=0 : (index>>31)!=0){')
s=s.replace('    U mask=0x87ff87ffu', '''    if constexpr(Mode==7){
        if(index>>31) return make_uint4(v.x,v.y,w,__ldcg(body+total*96+((index&0x7fffffffu)-1)*32+lane));
    }
    U mask=0x87ff87ffu''')
s=s.replace('    return make_uint4((v.x&mask)+bias,(v.y&mask)+bias,(w&mask)+bias,z+bias);','''    V out=make_uint4((v.x&mask)+bias,(v.y&mask)+bias,(w&mask)+bias,z+bias);
    if constexpr(Mode==6 || Mode==7){
        // Repair a single exceptional element directly from the tile header.
        if(index){
            U patch=(index&65535u)<<((index>>12)&16u);
            U target=index>>17;
            if(target==lane*4)out.x^=patch;
            if(target==lane*4+1)out.y^=patch;
            if(target==lane*4+2)out.z^=patch;
            if(target==lane*4+3)out.w^=patch;
        }
    }
    return out;''').replace('((index>>12)&16u)','((index>>12)&16u)')
s=s.replace('    else return -1;', '''    else if(mode==6)restore<6><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else if(mode==7)restore<7><<<total/4,128,0,stream>>>(wh,wl,result,total);
    else return -1;''')
s=s.replace('    #pragma unroll 4\n    for(int i=warp;', '    #pragma unroll 2\n    for(int i=warp;')
f.write_text(s)
f=root/'bench.py'
s=f.read_text().replace('if mode in (4,5):','if mode in (4,5,6,7):')
s=s.replace("        x=(flat-0x3640).view('u4').reshape(-1,32,4)",'''        delta12=(flat-0x3640)&0x87ff
        if mode>=6:
            bad=(mag<0x3640)|(mag>=0x3e40)
            cold=bad.sum(1)>1
            idx=((cold.cumsum()|0x80000000)*cold).astype('u4')
            rows,cols=np.where(bad&~cold[:,None])
            xor=(delta12+0x3640)^flat
            idx[rows]=(cols<<16)|xor[rows,cols]
        x=delta12.view('u4').reshape(-1,32,4)''')
s=s.replace('        if mode==4:', '        if mode in (4,7):')
s=s.replace("    restore=ct.CDLL(str(ROOT/'kernel/joint.so')).unpack_all","    restore=ct.CDLL(str(ROOT/'kernel/light.so')).unpack_all")
s=s.replace("    for code in configs:\n        fns[str(code)]=runner(enc[code//1000] if code>=1000 else proj,x,p,'joint',code)", """    for code in configs:
        fns[str(code)]=runner(enc[code//1000] if code>=1000 else proj,x,p,'light' if b-h<16 else 'joint',code)""")
s=s[:s.index('        run([7]')]+'''        run([7],[m*1000+z for m in [0,4,5,6,7] for z in [414,424,212,412]],[(64,58),(128,116),(64,52),(128,122)])
'''
f.write_text(s)
