"""Paper Fig. 7 on Qwen3-4B: reconstruct ONE layer's MLP output from the top-k components of each
method and measure how well the model still predicts its own top-1 token on D_gene.

Components (last token of each prompt, layer L):
  MLP neurons   a = z (down_proj input, 9,728),           decoder = W_down columns
  DEU (NaNA)    a = s_i v_i^T z (2,560),                  decoder = u_i
  Transcoder    a = relu(W_enc x_ln + b_enc) (163,840),   decoder = W_dec rows, + b_dec
                (mwhanna/qwen3-4b-transcoders, input = MLP input after RMSNorm)
  SAE           TopK SAE on the MLP output (81,920, k=64), trained by train_sae.py, + b_dec

Protocol A (paper): ONE global set of k components per method, chosen over the 100 prompts:
  neurons / SAE / transcoder by activation variance; DEU by SCA frequency (how often a subspace is
  in a prompt's top-k contribution set); Random DEU = k random subspaces.
Protocol B (target-aware, per prompt, added here): every method keeps the k components with the
  largest direct contribution to the target logit, a_j (d_j . t*), i.e. SCA applied to each basis.
Upper bounds: Full MLP (no change), Full TC, Full SAE.

  CUDA_VISIBLE_DEVICES=0 python compare_sae_tc.py --layer 30
"""
import argparse
import io
import json
import os
import random
from pathlib import Path

import torch
import zstandard
from safetensors.torch import load_file

from nana_qwen import NaNA

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / 'assets'
DATA = ROOT.parent / 'code' / 'dataset'
OUT = ROOT / os.environ.get('NANA_RESULTS', 'results')
KS = [1, 2, 5, 10, 20, 30, 50, 100, 200, 500, 1000]


class Basis:
    """Activations a [m] and decoder rows D [m, d] for one prompt, plus a constant bias [d]."""

    def __init__(self, a, D, bias=None):
        self.a, self.D, self.bias = a, D, bias

    def rebuild(self, idx):
        y = self.a[idx] @ self.D[idx]
        return y if self.bias is None else y + self.bias

    def full(self):
        return self.rebuild(torch.arange(self.a.numel(), device=self.a.device))


def load_tc(layer, device):
    w = load_file(str(ASSETS / f'layer_{layer}.safetensors'))
    return {k: v.to(device, torch.float32) for k, v in w.items()}


def load_sae(layer, device):
    ck = torch.load(ROOT / os.environ.get('NANA_SAE_DIR', 'assets_sae') / f'topk_sae_L{layer}.pt', map_location=device)
    sd = {k: v.float() for k, v in ck['state_dict'].items()}
    return sd, ck


@torch.no_grad()
def capture(nn, text, layer):
    """Last-token MLP input (post-RMSNorm), down_proj input z and MLP output y at `layer`."""
    got = {}
    mlp = nn.mlp(layer)
    h1 = mlp.register_forward_hook(lambda m, i, o: got.update(x=i[0][0, -1].float(), y=o[0, -1].float()))
    h2 = nn.down(layer).register_forward_hook(lambda m, i, o: got.update(z=i[0][0, -1].float()))
    try:
        logits = nn.model(**nn.encode(text)).logits[0, -1].float()
    finally:
        h1.remove()
        h2.remove()
    return got, logits


@torch.no_grad()
def run_injected(nn, text, layer, y_new):
    def hook(_m, _i, o):
        o = o.clone()
        o[0, -1] = y_new.to(o.dtype)
        return o
    h = nn.mlp(layer).register_forward_hook(hook)
    try:
        return nn.model(**nn.encode(text)).logits[0, -1].float()
    finally:
        h.remove()


def bases(nn, got, layer, tc, sae, sae_scale):
    U, S, Vh = nn.svd(layer)
    W = nn.W_down(layer)                                         # [d, n]
    out = {'MLP neurons': Basis(got['z'], W.T),
           'DEU (NaNA)': Basis(S * (Vh @ got['z']), U.T)}
    out['Transcoder'] = Basis(torch.relu(tc['W_enc'] @ got['x'] + tc['b_enc']), tc['W_dec'], tc['b_dec'])
    if sae is not None:
        xs = got['y'] / sae_scale
        pre = (xs - sae['b_dec']) @ sae['W_enc'] + sae['b_enc']
        val, idx = torch.topk(pre, sae['k'])
        f = torch.zeros_like(pre).scatter_(0, idx, torch.relu(val))
        out['SAE (TopK)'] = Basis(f, sae['W_dec_scaled'], sae['b_dec_scaled'])  # shared, scaled once in main()
    return out


@torch.no_grad()
def fvu_on_pile(nn, layer, tc, sae, sae_scale, n_seq=32, seq_len=128):
    """Fraction of variance unexplained by Full TC / Full SAE on held-out Pile text (not used for training:
    the SAE trained on the start of val.jsonl.zst; these sequences come from the end of the 2M-token stream
    is not guaranteed, so we read from the test split if present, else the tail of val)."""
    path = ASSETS / 'test.jsonl.zst'
    if not path.exists():
        path = ASSETS / 'val.jsonl.zst'
    seqs, buf = [], []
    with open(path, 'rb') as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding='utf-8')
        for line in reader:
            buf += nn.tok.encode(json.loads(line)['text'])
            while len(buf) >= seq_len and len(seqs) < n_seq:
                seqs.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(seqs) >= n_seq:
                break
    got = {}
    mlp = nn.mlp(layer)
    h = mlp.register_forward_hook(lambda m, i, o: got.update(x=i[0][:, 1:].float(), y=o[:, 1:].float()))
    try:
        nn.model(input_ids=torch.tensor(seqs, device=nn.device))
    finally:
        h.remove()
    x = got['x'].reshape(-1, got['x'].shape[-1])
    y = got['y'].reshape(-1, got['y'].shape[-1])
    var = (y - y.mean(0)).pow(2).sum()
    res = {'tokens': int(y.shape[0])}
    yh = torch.relu(x @ tc['W_enc'].T + tc['b_enc']) @ tc['W_dec'] + tc['b_dec']
    res['transcoder_fvu'] = float((yh - y).pow(2).sum() / var)
    res['transcoder_mean_L0'] = float((torch.relu(x @ tc['W_enc'].T + tc['b_enc']) > 0).float().sum(1).mean())
    if sae is not None:
        xs = y / sae_scale
        pre = (xs - sae['b_dec']) @ sae['W_enc'] + sae['b_enc']
        val, idx = torch.topk(pre, sae['k'], dim=-1)
        f = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(val))
        yh = (f @ sae['W_dec'] + sae['b_dec']) * sae_scale
        res['sae_fvu'] = float((yh - y).pow(2).sum() / var)
    return res


def mean_stats(rows, samples=None):
    n = len(rows)
    out = {'mean_rank': sum(r['rank'] for r in rows) / n, 'median_rank': sorted(r['rank'] for r in rows)[n // 2],
           'mean_prob': sum(r['prob'] for r in rows) / n, 'top1_acc': sum(r['top1'] for r in rows) / n}
    if samples is not None:
        # logit recovery: 0 = as if this layer's MLP output were zero, 1 = the full MLP (per prompt, then mean)
        rec = [(r['logit'] - s['logit_zero']) / (s['logit_full'] - s['logit_zero'])
               for r, s in zip(rows, samples) if abs(s['logit_full'] - s['logit_zero']) > 1e-3]
        out['logit_recovery'] = sum(rec) / len(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', type=int, default=30)
    ap.add_argument('--no_sae', action='store_true')
    args = ap.parse_args()
    L = args.layer
    nn = NaNA()
    tc = load_tc(L, nn.device)
    sae, sae_scale = None, None
    if not args.no_sae:
        sd, ck = load_sae(L, nn.device)
        sae = dict(sd, k=ck['k'])
        sae_scale = ck['scale']
        sae['W_dec_scaled'] = sae['W_dec'] * sae_scale   # one copy for all prompts (a per-prompt copy ran out of memory)
        sae['b_dec_scaled'] = sae['b_dec'] * sae_scale
    res = {'layer': L, 'fvu_pile': fvu_on_pile(nn, L, tc, sae, sae_scale)}
    print(res['fvu_pile'], flush=True)

    prompts = [v['prompt'] for v in json.loads((DATA / 'pos_divprompt_target.json').read_text()).values()]
    samples = []
    for p in prompts:
        got, logits = capture(nn, p, L)
        tid = int(logits.argmax())
        zero = run_injected(nn, p, L, torch.zeros_like(got['y']))
        samples.append({'p': p, 'tid': tid, 'b': bases(nn, got, L, tc, sae, sae_scale), 'y': got['y'],
                        'logit_full': float(logits[tid]), 'logit_zero': float(zero[tid]),
                        'zero_stats': nn.target_stats(zero, tid)})
    methods = list(samples[0]['b'])
    tstar = lambda s: nn.W_U[s['tid']]  # noqa: E731

    # fidelity of each method's full reconstruction at this layer, on the D_gene last tokens
    res['fvu_dgene_last_token'] = {}
    Y = torch.stack([s['y'] for s in samples])
    var = (Y - Y.mean(0)).pow(2).sum()
    for m in methods:
        Yh = torch.stack([s['b'][m].full() for s in samples])
        res['fvu_dgene_last_token'][m] = float((Yh - Y).pow(2).sum() / var)

    def evaluate(select):
        """select(sample, method, k) -> index tensor; returns {method: [{k, stats}]}"""
        table = {}
        for m in select['methods']:
            rows = []
            for k in KS:
                per = []
                for s in samples:
                    idx = select['fn'](s, m, k)
                    y_new = s['b'][m if m != 'Random DEU' else 'DEU (NaNA)'].rebuild(idx)
                    per.append(nn.target_stats(run_injected(nn, s['p'], L, y_new), s['tid']))
                rows.append({'k': k, **mean_stats(per, samples)})
            table[m] = rows
            print(m, [(r['k'], round(r['top1_acc'], 2), round(r['logit_recovery'], 2)) for r in rows], flush=True)
        return table

    # ---------- protocol A (paper): global sets
    glob = {}
    for m in methods:
        A = torch.stack([s['b'][m].a for s in samples])        # [100, m]
        if m == 'DEU (NaNA)':
            C = torch.stack([s['b'][m].a * (s['b'][m].D @ tstar(s)) for s in samples])
            glob[m] = {}
            for k in KS:
                top = torch.topk(C, k, dim=1).indices
                freq = torch.zeros(C.shape[1], device=C.device).index_add_(0, top.flatten(), torch.ones(top.numel(), device=C.device))
                score = freq * 1e6 + C.sum(0) / C.abs().sum()     # frequency, ties by total contribution
                glob[m][k] = torch.topk(score, k).indices
        else:
            var_a = A.var(0)
            order = torch.argsort(var_a, descending=True)
            glob[m] = {k: order[:k] for k in KS}
    rnd = {k: torch.tensor(sorted(random.Random(k).sample(range(samples[0]['b']['DEU (NaNA)'].a.numel()), k)),
                           device=nn.device) for k in KS}

    def sel_a(s, m, k):
        return rnd[k] if m == 'Random DEU' else glob[m][k]
    print('== protocol A (paper: variance / SCA frequency, global sets)', flush=True)
    res['protocol_A'] = evaluate({'methods': methods + ['Random DEU'], 'fn': sel_a})

    # ---------- protocol B: per-prompt, target-aware for every basis
    def sel_b(s, m, k):
        if m == 'Random DEU':
            return rnd[k]
        b = s['b'][m]
        return torch.topk(b.a * (b.D @ tstar(s)), min(k, b.a.numel())).indices
    print('== protocol B (per prompt, direct contribution to the target logit)', flush=True)
    res['protocol_B'] = evaluate({'methods': methods + ['Random DEU'], 'fn': sel_b})

    # ---------- upper bounds
    res['upper'] = {'Full MLP': mean_stats([nn.target_stats(capture(nn, s['p'], L)[1], s['tid']) for s in samples], samples),
                    'Zero MLP (lower)': mean_stats([s['zero_stats'] for s in samples], samples)}
    for m in ('Transcoder', 'SAE (TopK)'):
        if m in methods:
            res['upper'][f'Full {m}'] = mean_stats(
                [nn.target_stats(run_injected(nn, s['p'], L, s['b'][m].full()), s['tid']) for s in samples], samples)
    res['active_per_prompt'] = {m: sum(int((s['b'][m].a != 0).sum()) for s in samples) / len(samples) for m in methods}
    print(json.dumps({'upper': res['upper'], 'fvu_dgene': res['fvu_dgene_last_token'],
                      'active': res['active_per_prompt']}, indent=1), flush=True)
    (OUT / f'X4_sae_tc_L{L}.json').write_text(json.dumps(res, indent=1))
    print('saved', OUT / f'X4_sae_tc_L{L}.json')


if __name__ == '__main__':
    main()
