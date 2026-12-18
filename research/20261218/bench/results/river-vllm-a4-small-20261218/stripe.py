"""Group 16 adjacent output tiles at each K offset. Interleave the matching G128 scales."""
from pathlib import Path
p=Path(__file__).parent/'kernel'
s=(p/'load.cuh').read_text()
s=s.replace('__ldcg(w + (i + u*k16)*32)','__ldcg(weights + ((col/16*k16+i)*16+(col%16)+u)*32+lane)')
(p/'stripe.cuh').write_text(s)
for name,target in [('flex.cu','stripe.cu'),('eight.cuh','eight_stripe.cuh')]:
    s=(p/name).read_text()
    s=s.replace('"load.cuh"','"stripe.cuh"').replace('"eight.cuh"','"eight_stripe.cuh"')
    s=s.replace('((col+u)*tiles+g)*32','((col/16*tiles+g)*16+col%16+u)*32')
    s=s.replace('int ci=(col+u)*16+j*8+2*h;', 'int ci=(col%16+u)*16+j*8+2*h;')
    s=s.replace('ws+(g/4)*n+ci','ws+(col/16*(k/128)+g/4)*256+ci')
    s=s.replace('int ci=(g/4)*n+(col+u)*16+r;','int ci=(col/16*(k/128)+g/4)*256+(col%16+u)*16+r;')
    (p/target).write_text(s)
