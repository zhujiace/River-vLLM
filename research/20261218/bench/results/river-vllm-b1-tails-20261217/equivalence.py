"""At full width route B should be a bit-identical alternative to the BF16 path."""
from infer import *

if __name__=='__main__':
    from vllm import SamplingParams
    torch.set_num_threads(8)
    out=Path(os.environ['RIVER_CASE_DIR'])
    rows=load_inputs(8)
    llm=tails.build('b8192',.7,run/'cal01/scores.json')
    params=SamplingParams(**sampling_options())
    checks=[]
    for i,row in enumerate(rows):
        llm.collective_rpc(install)
        try:
            rec=generate_group(llm,params,[row],'b8192-check',i)
        finally:
            depths,=llm.collective_rpc(finish)
        validate_group(rec,'b8192-check',i,[row])
        ref=json.loads((run/'bf16-100-01'/f'group-{i:03}.json').read_text())
        req=rec['requests'][0]
        assert req==ref['requests'][0], i
        assert len(depths)==len(req['token_ids'])-1
        checks.append(dict(i=i,tokens=len(depths)+1,tail_steps=sum(d[0]<16 for d in depths)))
        assert checks[-1]['tail_steps']>0
    save_new(out/'checks.json',checks)
    print('BF16 full-width equality',checks)
