"""Paper Fig. 7 in its original setting: GPT-2 small, layer 10, with the SAME public baselines the paper used.

  SAE         tommmcgrath/gpt2-small-mlp-out-saes, blocks.10.hook_mlp_out, 24,576 features (sae_lens 2.1.3)
  Transcoder  pchlenski/gpt2-transcoders, blocks.10.ln2.hook_normalized -> blocks.10.hook_mlp_out, 24,576 features

Both were trained on TransformerLens activations (fold_ln, center_writing_weights), so:
  * transcoder input  = LayerNorm-normalised residual, before ln_2's weight and bias;
  * MLP output target = the HF MLP output minus its mean over the hidden dimension. A constant vector added to
    GPT-2's residual stream is removed by every later LayerNorm, so injecting a centred reconstruction is exact.
  * the SAE was trained with normalize_activations: inputs scaled by sqrt(d) / mean norm, estimated here on Pile text.
Neurons and DEUs include c_proj's bias, so their full reconstruction is the true MLP output.
Selection protocols A (paper) and B (target-aware) as in compare_sae_tc.py.

  CUDA_VISIBLE_DEVICES=1 NANA_MODEL=.../gpt2-small NANA_RESULTS=results_gpt2_small python compare_gpt2_paper.py
"""
import io
import json
import os
import random
import sys
import types
from pathlib import Path

import torch
import zstandard
from safetensors.torch import load_file

from compare_sae_tc import Basis, mean_stats, run_injected
from nana_qwen import NaNA

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / 'assets'
B = ASSETS / 'gpt2_paper_baselines'
OUT = ROOT / os.environ.get('NANA_RESULTS', 'results_gpt2_small')
KS = [1, 2, 5, 10, 20, 30, 50, 60, 100, 200, 500]
L = 10


def load_baselines(device):
    sys.path.insert(0, str(ROOT.parent / 'code'))          # the transcoder pickle needs the official sae_training package
    sys.modules.setdefault('wandb', types.ModuleType('wandb'))
    tc = torch.load(B / 'final_sparse_autoencoder_gpt2-small_blocks.10.ln2.hook_normalized_24576.pt',
                    map_location='cpu', weights_only=False)['state_dict']
    tc = {k: v.float().to(device) for k, v in tc.items()}
    sae = load_file(str(B / 'sae_group_gpt2_blocks.10.hook_mlp_out_24576:v0' / 'sae_weights.safetensors'))
    sae = {k: v.float().to(device) for k, v in sae.items()}
    return tc, sae


@torch.no_grad()
def grab(nn, input_ids):
    """Residual entering ln_2, down-projection input z, and MLP output y (all positions)."""
    got = {}
    blk = nn.layers[L]
    hs = [blk.ln_2.register_forward_hook(lambda m, i, o: got.update(res=i[0].float())),
          nn.down(L).register_forward_hook(lambda m, i, o: got.update(z=i[0].float())),
          blk.mlp.register_forward_hook(lambda m, i, o: got.update(y=o.float()))]
    try:
        logits = nn.model(input_ids=input_ids).logits[0, -1].float()
    finally:
        for h in hs:
            h.remove()
    return got, logits


def normalized(nn, res):
    eps = nn.layers[L].ln_2.eps
    c = res - res.mean(-1, keepdim=True)
    return c / torch.sqrt(c.pow(2).mean(-1, keepdim=True) + eps)


def centred(y):
    return y - y.mean(-1, keepdim=True)


def pile_ids(nn, n_seq=32, seq_len=128):
    seqs, buf = [], []
    with open(ASSETS / 'val.jsonl.zst', 'rb') as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding='utf-8'):
            buf += nn.tok.encode(json.loads(line)['text'])
            while len(buf) >= seq_len - 1 and len(seqs) < n_seq:
                seqs.append([nn.tok.bos_token_id] + buf[:seq_len - 1])   # sae_lens / TL prepend BOS
                buf = buf[seq_len - 1:]
            if len(seqs) >= n_seq:
                return torch.tensor(seqs, device=nn.device)


def main():
    nn = NaNA()
    assert nn.arch == 'gpt2' and nn.n_layers == 12, 'GPT-2 small only'
    tc, sae = load_baselines(nn.device)
    U, S, Vh = nn.svd(L)
    W = nn.W_down(L)
    b_out = nn.down(L).bias.float()

    def tc_acts(xn):
        return torch.relu((xn - tc['b_dec']) @ tc['W_enc'] + tc['b_enc'])

    def sae_acts(yc, s):
        return torch.relu((yc * s) @ sae['W_enc'] + sae['b_enc']) * sae['scaling_factor']

    # Pile: estimate the SAE's input scale, and measure both proxies' reconstruction error
    got, _ = grab(nn, pile_ids(nn))
    res = got['res'].reshape(-1, got['res'].shape[-1])
    yc = centred(got['y'].reshape(-1, got['y'].shape[-1]))
    s = float(yc.shape[-1] ** 0.5 / yc.norm(dim=-1).mean())
    var = (yc - yc.mean(0)).pow(2).sum()
    tc_hat = tc_acts(normalized(nn, res)) @ tc['W_dec'] + tc['b_dec_out']
    sae_hat = (sae_acts(yc, s) @ sae['W_dec'] + sae['b_dec']) / s
    out = {'layer': L, 'sae_input_scale': s, 'fvu_pile': {
        'tokens': int(yc.shape[0]),
        'transcoder_fvu': float((tc_hat - yc).pow(2).sum() / var),
        'transcoder_mean_L0': float((tc_acts(normalized(nn, res)) > 0).float().sum(1).mean()),
        'sae_fvu': float((sae_hat - yc).pow(2).sum() / var),
        'sae_mean_L0': float((sae_acts(yc, s) > 0).float().sum(1).mean())}}
    print(out['fvu_pile'], 'scale', s, flush=True)

    prompts = [v['prompt'] for v in json.loads((ROOT.parent / 'code/dataset/pos_divprompt_target.json').read_text()).values()]
    samples = []
    for p in prompts:
        ids = nn.encode(p)['input_ids']
        g, logits = grab(nn, ids)
        tid = int(logits.argmax())
        zt, yt, rt = g['z'][0, -1], g['y'][0, -1], g['res'][0, -1]
        zero = run_injected(nn, p, L, torch.zeros_like(yt))
        b = {'MLP neurons': Basis(zt, W.T, b_out), 'DEU (NaNA)': Basis(S * (Vh @ zt), U.T, b_out),
             'Transcoder': Basis(tc_acts(normalized(nn, rt)), tc['W_dec'], tc['b_dec_out']),
             'SAE': Basis(sae_acts(centred(yt), s), sae['W_dec'] / s, sae['b_dec'] / s)}
        samples.append({'p': p, 'tid': tid, 'b': b, 'y': yt, 'logit_full': float(logits[tid]),
                        'logit_zero': float(zero[tid]), 'zero_stats': nn.target_stats(zero, tid)})
    methods = list(samples[0]['b'])
    tstar = lambda smp: nn.W_U[smp['tid']]  # noqa: E731

    Y = torch.stack([centred(x['y']) for x in samples])
    vY = (Y - Y.mean(0)).pow(2).sum()
    out['fvu_dgene_last_token'] = {m: float((torch.stack([centred(x['b'][m].full()) for x in samples]) - Y).pow(2).sum() / vY)
                                   for m in methods}
    out['active_per_prompt'] = {m: sum(int((x['b'][m].a != 0).sum()) for x in samples) / len(samples) for m in methods}

    def evaluate(fn):
        table = {}
        for m in methods + ['Random DEU']:
            rows = []
            for k in KS:
                per = [nn.target_stats(run_injected(nn, x['p'], L, x['b'][m if m != 'Random DEU' else 'DEU (NaNA)'].rebuild(fn(x, m, k))), x['tid'])
                       for x in samples]
                rows.append({'k': k, **mean_stats(per, samples)})
            table[m] = rows
            print(m, [(r['k'], round(r['top1_acc'], 2), round(r['mean_rank'], 1)) for r in rows], flush=True)
        return table

    glob = {}
    for m in methods:
        A = torch.stack([x['b'][m].a for x in samples])
        if m == 'DEU (NaNA)':
            C = torch.stack([x['b'][m].a * (x['b'][m].D @ tstar(x)) for x in samples])
            glob[m] = {}
            for k in KS:
                top = torch.topk(C, min(k, C.shape[1]), dim=1).indices
                freq = torch.zeros(C.shape[1], device=C.device).index_add_(0, top.flatten(), torch.ones(top.numel(), device=C.device))
                glob[m][k] = torch.topk(freq * 1e6 + C.sum(0) / C.abs().sum(), min(k, C.shape[1])).indices
        else:
            order = torch.argsort(A.var(0), descending=True)
            glob[m] = {k: order[:k] for k in KS}
    n_deu = samples[0]['b']['DEU (NaNA)'].a.numel()
    rnd = {k: torch.tensor(sorted(random.Random(k).sample(range(n_deu), min(k, n_deu))), device=nn.device) for k in KS}
    print('== protocol A (paper)', flush=True)
    out['protocol_A'] = evaluate(lambda x, m, k: rnd[k] if m == 'Random DEU' else glob[m][k])

    def sel_b(x, m, k):
        if m == 'Random DEU':
            return rnd[k]
        b = x['b'][m]
        return torch.topk(b.a * (b.D @ tstar(x)), min(k, b.a.numel())).indices
    print('== protocol B (target-aware)', flush=True)
    out['protocol_B'] = evaluate(sel_b)
    out['upper'] = {'Full MLP': mean_stats([nn.target_stats(grab(nn, nn.encode(x['p'])['input_ids'])[1], x['tid']) for x in samples], samples),
                    'Zero MLP (lower)': mean_stats([x['zero_stats'] for x in samples], samples)}
    for m, name in (('Transcoder', 'Full Transcoder'), ('SAE', 'Full SAE')):
        out['upper'][name] = mean_stats([nn.target_stats(run_injected(nn, x['p'], L, x['b'][m].full()), x['tid']) for x in samples], samples)
    print(json.dumps({'upper': out['upper'], 'fvu_dgene': out['fvu_dgene_last_token'], 'active': out['active_per_prompt']}, indent=1))
    (OUT / f'X4_sae_tc_L{L}.json').write_text(json.dumps(out, indent=1))
    print('saved', OUT / f'X4_sae_tc_L{L}.json')


if __name__ == '__main__':
    main()
