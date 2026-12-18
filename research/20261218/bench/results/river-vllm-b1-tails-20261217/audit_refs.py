from score import *
rows=load_inputs(64)
for tau in (50,70):
    folder=archive/f'serial{tau}'
    meta=read(folder/'metadata.json')
    assert meta['sampling']==sampling_options() and meta['b']==1 and meta['threshold']==tau/100
    groups=[]
    for i,row in enumerate(rows):
        g=read(folder/f'group-{i:03}.json')
        validate_group(g,spec_hash(meta),i,[row])
        groups.append(g)
    r=evaluate(groups,rows)
    print(tau,{k:v for k,v in r.items() if k not in ['marks','examples']})
