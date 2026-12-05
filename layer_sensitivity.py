"""Which single layer's MLP matters most for D_gene? Zero the last-token MLP output at one layer."""
import json
import os
from pathlib import Path

import torch

from compare_sae_tc import run_injected
from nana_qwen import NaNA

ROOT = Path(__file__).resolve().parent
nn = NaNA()
prompts = [v['prompt'] for v in json.loads((ROOT.parent / 'code/dataset/pos_divprompt_target.json').read_text()).values()]
tids = [int(nn.model(**nn.encode(p)).logits[0, -1].argmax()) for p in prompts]
res = {}
for L in range(nn.n_layers):
    st = [nn.target_stats(run_injected(nn, p, L, torch.zeros(nn.W_E.shape[1], device=nn.device)), t) for p, t in zip(prompts, tids)]
    res[L] = {'top1_acc': sum(s['top1'] for s in st) / len(st), 'mean_rank': sum(s['rank'] for s in st) / len(st),
              'mean_prob': sum(s['prob'] for s in st) / len(st)}
    print(L, res[L], flush=True)
(ROOT / os.environ.get('NANA_RESULTS', 'results') / 'X5_layer_zero_mlp.json').write_text(json.dumps(res, indent=1))
