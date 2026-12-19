"""Measure packed queues with real GQA, KV, gather and scatter on one decode state."""
from unittest.mock import patch
import json
import torch
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.utils import torch_utils
from river_vllm.streams import _select, _context, _publish
from river_vllm.paged_gqa import decode_attention
from micro import OUT, measure
from speed import archive, schedule
import lean


class Track(lean.Switch):
    def forward(self, positions, ids, *args):
        self.inputs = (get_forward_context(), positions, ids)
        super().forward(positions, ids, *args)


def install(worker):
    manager = worker.model_runner.cudagraph_manager
    dec = worker.model_runner.river_decoder
    original = manager.run_fullgraph
    worker.steps = 0

    def replay(desc):
        worker.steps += 1
        if worker.steps != 64:
            return original(desc)
        assert desc.num_tokens == 128
        ctx, pos, ids = dec.inputs
        main = torch.cuda.current_stream()
        aux = torch.cuda.Stream()
        aux.wait_stream(main)
        with torch.cuda.stream(aux), torch.inference_mode(), override_forward_context(ctx), \
                patch.object(torch_utils, 'current_stream', return_value=aux), decode_attention(dec.body,128):
            slots = next(iter(ctx.slot_mapping.values()))
            assert slots.min().item() >= 0
            layer = dec.body.layers[7]
            name = layer.self_attn.attn.layer_name
            x = dec.body.embed_input_ids(ids)
            r = x.clone()
            out = torch.empty_like(x)
            residual = torch.empty_like(r)
            result = dict(lengths=ctx.attn_metadata[name].seq_lens.tolist(),times={})
            perm = torch.randperm(128,device=x.device,dtype=torch.int32)
            # No gate, time production and consumption of a compacted stage.
            for n in range(16,129,16):
                rows = perm[:n]
                def stage(call):
                    mapped, idx, p, h, res = _select(rows,slots,pos,x,r)
                    with _context(name,mapped,idx):
                        y, res = call(p,h,res)
                    _publish(rows,y,res,out,residual)
                fns = dict(bf=lambda: stage(layer), a4=lambda: stage(layer._forward_quant))
                if n in (64,128):
                    direct_r = x[:n].clone()
                    def direct():
                        return layer(pos[:n], x[:n], direct_r)
                    # Use the prefix of the slot table for the direct BF16 reference.
                    def full():
                        with _context(name, slots[:n], None):
                            return direct()
                    fns['full'] = full
                samples = [measure(fns,repeat=24) for _ in range(3)]
                assert torch.isfinite(out[rows.long()]).all() and torch.isfinite(residual[rows.long()]).all()
                result['times'][n] = samples
                print('layer', n, samples)
                torch.cuda.empty_cache()
            (OUT/'layers.json').write_text(json.dumps(result,indent=2))
        main.wait_stream(aux)
        # Standard replay overwrites all current slots before causal attention reads them.
        return original(desc)

    manager.run_fullgraph = replay


if __name__ == '__main__':
    torch.set_num_threads(8)
    torch.manual_seed(53)
    print(torch.__version__,torch.version.cuda,torch.cuda.get_device_properties(0))
    with patch.object(lean,'Switch',Track):
        llm = lean.build('hetero',128,.70,async_mode=False)
    llm.collective_rpc(install)
    data,_ = schedule(128)
    archive.generate(llm,data['timing'][0],66)
    assert (OUT/'layers.json').exists()
