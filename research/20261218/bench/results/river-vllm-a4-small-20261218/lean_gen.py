"""One physical packed projection layout for both mixed kernels and pure INT4."""
from pathlib import Path
d=Path(__file__).parent
p=d/'kernel'
s=(p/'a4.cu').read_text()
s=s.replace('((col+u)*tiles+g)*32','((col/16*tiles+g)*16+col%16+u)*32')
s=s.replace('int ci=(col+u)*16+j*8+2*h;', 'int ci=(col%16+u)*16+j*8+2*h;')
s=s.replace('ws+(g/4)*n+ci','ws+(col/16*(k/128)+g/4)*256+ci')
s=s.replace('    int panels=(m+15)/16+(!tail);','    if(!tail)return -1;\n    int panels=m/16;')
(p/'tail.cu').write_text(s)
s=(p/'switch4.cpp').read_text().replace('const pybind11::function& small_body) const','const pybind11::function& small_body, const pybind11::function& late_body) const').replace('conditional.size = 4','conditional.size = 5').replace('capture_body(params.conditional.phGraph_out[3], small_body);','capture_body(params.conditional.phGraph_out[3], small_body);\n    capture_body(params.conditional.phGraph_out[4], late_body);')
(p/'switch5.cpp').write_text(s)
s=(p/'route4.cu').read_text().replace('B-total<16?3:1','B-total<16?3:total<16?4:1')
(p/'route5.cu').write_text(s)
s=(d/'compact.py').read_text().replace('select_ops','lean_ops').replace('switch4','switch5').replace('route4','route5')
s=s.replace('                    graph.capture_switch(handle,high,mixed,low,small)','''                    def late():
                        plan.late=True
                        try:
                            mixed()
                        finally:
                            plan.late=False
                    graph.capture_switch(handle,high,mixed,low,small,late)''')
(d/'lean.py').write_text(s)
