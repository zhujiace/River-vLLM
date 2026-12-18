"""Pure BF16 on the same River runner, graph, KV allocation and attention path."""
import sys
from unittest.mock import patch

import torch
from river_vllm import row_decode
from river_vllm.paged_gqa import decode_attention
from vllm.utils import torch_utils
import speed
import optimized

class Full(row_decode.RowDecode):
    def forward(self, positions, ids, output, selected_depth):
        self.row_depths[len(ids)] = torch.full_like(ids,16,dtype=torch.int32)
        with patch.object(torch_utils,'current_stream',return_value=torch.cuda.current_stream()),decode_attention(self.body,len(ids)):
            x,r=self.body.embed_input_ids(ids),None
            for layer in self.body.layers:
                x,r=layer(positions,x,r)
            output.copy_(self.body.norm(x,r)[0])
            selected_depth.fill_(16)

if __name__=='__main__':
    speed.build=optimized.build
    with patch.object(row_decode,'RowDecode',Full):
        speed.main('hetero',int(sys.argv[1]),.8,3)
