"""Correctness checks for the Qwen3 port before running experiments."""
import time

import torch

from nana_qwen import NaNA, default_layers, setup_env

setup_env()
t0 = time.time()
nn = NaNA()
print(f'load {time.time() - t0:.1f}s, layers={nn.n_layers}, d={nn.W_E.shape[1]}')
text, target = 'The cat looks very', ' happy'
tid = nn.token_id(target)
print('target ids', nn.tok.encode(target, add_special_tokens=False), 'decoded', repr(nn.tok.decode([tid])))
layers = default_layers(nn.n_layers)
z, logits = nn.capture(text, layers)
print('clean top-10:', nn.top_tokens(logits, 10))
print('clean target', nn.target_stats(logits, tid))

# 1. SVD reconstructs W_down; sum_i c_i equals (W_down z) . t*
for l in (layers[0], layers[len(layers) // 2], layers[-1]):
    U, S, Vh = nn.svd(l)
    W = nn.W_down(l)
    rec = (U * S) @ Vh
    d, e, c = nn.sca(z[l], l, tid)
    direct = (W @ z[l]) @ nn.W_U[tid]
    print(f'L{l}: r={S.numel()} |W-USV|/|W|={float((W - rec).norm() / W.norm()):.2e} '
          f'sum c={float(c.sum()):.4f} direct={float(direct):.4f} positive c={int((c > 0).sum())}')

# 2. rebuilding with all subspaces (gene) / ablating none reproduces the clean model
r = nn.svd(layers[0])[1].numel()
all_idx = torch.arange(r)
full = nn.run_with(text, {l: nn.rebuild_fn(l, all_idx, 'gene') for l in layers})
none = nn.run_with(text, {l: nn.rebuild_fn(l, torch.tensor([], dtype=torch.long), 'abla') for l in layers})
for name, lg in (('gene all', full), ('abla none', none)):
    print(f'{name}: max |dlogit|={float((lg - logits).abs().max()):.4f} target', nn.target_stats(lg, tid))
print(f'total {time.time() - t0:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB')
