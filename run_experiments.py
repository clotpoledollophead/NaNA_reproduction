"""Reproduce the NaNA experiments on Qwen3-4B. Each experiment writes JSON to results/.

  E1 interp    Subspace interpretation: W_down effectors, W_up/W_gate detectors (paper §2.2, Table 1).
  E2 case      'The cat looks very' -> ' happy': top-k rebuild/ablation vs random (Fig. 2/38),
               top-15 tokens per k (Fig. 3).
  E3 scale     Scale one high-contribution subspace by alpha (Fig. 4): logit lens of the layer's
               MLP output and the model's next-token prediction.
  E4 gene      D_gene: 100 positive-adjective prefixes, target = model's own top-1 (Fig. 5).
  E5 freq      D_target / D_prefix: per-layer frequency of top-10 SCA subspaces (Fig. 6, Table 1).
  E6 anchors   20 anchor cases (Table 8, App. H) at a few k.
  E7 cost      Runtime / memory: one projection fully interpreted (Table 2), pathway extraction (Fig. 8).
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch

from nana_qwen import NaNA, default_layers, seeded_random_idx, setup_env

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'code' / 'dataset'  # clone of github.com/minxue29031/NaNA next to this repository
OUT = ROOT / os.environ.get('NANA_RESULTS', 'results')
KS = [int(k) for k in os.environ.get('NANA_KS', '1,2,3,5,10,15,20,30,50,100').split(',')]  # override for wide models

ANCHORS = [  # paper Table 8
    ('The cat looks very', ' happy'), ('Code snippet: for i in range(5): print', '('),
    ('The square root of 64 is', ' 8'), ('The dogs in the park', ' are'),
    ('The capital of Germany is', ' Berlin'), ('Water boils at 100 degrees', ' Celsius'),
    ("Code snippet: for char in 'hello': print", '(char'), ('John and Mary went to the', ' church'),
    ("She didn't see the sign, so she", ' didn'), ('She quickly ran to the', ' door'),
    ('The sun rises in the', ' east'), ('The food was not bad, it was', ' good'),
    ('The boy who cried wolf finally', ' got'), ('The committee decided to postpone the', ' vote'),
    ('During the thunderstorm, the lights', ' of'), ('The movie was thrilling but also', ' sad'),
    ('The recipe calls for two cups of', ' sugar'), ('To solve the equation, one must first', ' simplify'),
    ('Alice gave Bob the book because she', ' wanted'), ('If I had studied harder, I', ' would'),
]


def save(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    print('saved', OUT / f'{name}.json')


def load_pairs(fname):
    d = json.loads((DATA / fname).read_text())
    return [(v['prompt'], v.get('target', v.get('target_token'))) for v in d.values()]


def pathway(nn, text, tid, layers):
    """Clean pass + per-layer SCA ranking (descending signed contribution)."""
    z, logits = nn.capture(text, layers)
    order = {}
    for l in layers:
        _, _, c = nn.sca(z[l], l, tid)
        order[l] = (torch.argsort(c, descending=True), c)
    return logits, order


def intervene(nn, text, tid, layers, order, k, mode, rand_seed=None):
    fns = {}
    for l in layers:
        if rand_seed is None:
            idx = order[l][0][:k]
        else:
            idx = seeded_random_idx(order[l][1].numel(), k, rand_seed * 1000 + l).to(nn.device)
        fns[l] = nn.rebuild_fn(l, idx, mode)
    return nn.run_with(text, fns)


# ------------------------------------------------------------------ E1
def e1_interp(nn, args):
    res = {}
    layers = default_layers(nn.n_layers)
    picks = args.interp_layers or sorted({layers[round(i * (len(layers) - 1) / 4)] for i in range(5)})
    for l in picks:
        res[l] = {kind: nn.interpret(l, kind, range(args.n_sub), k=20) for kind in nn.kinds}
    save('E1_interp', res)


# ------------------------------------------------------------------ E2
def e2_case(nn, args):
    text, target = 'The cat looks very', ' happy'
    tid = nn.token_id(target)
    layers = default_layers(nn.n_layers)
    logits, order = pathway(nn, text, tid, layers)
    res = {'text': text, 'target': target, 'layers': layers, 'original': nn.target_stats(logits, tid),
           'original_top15': nn.top_tokens(logits, 15), 'curves': {}, 'top15': {}}
    for mode in ('gene', 'abla'):
        for kind in ('topk', 'random'):
            rows = []
            for k in KS:
                if kind == 'topk':
                    lg = intervene(nn, text, tid, layers, order, k, mode)
                    st = nn.target_stats(lg, tid)
                    res['top15'].setdefault(mode, {})[k] = nn.top_tokens(lg, 15)
                else:  # mean over 5 random draws
                    runs = [nn.target_stats(intervene(nn, text, tid, layers, order, k, mode, s), tid) for s in range(5)]
                    st = {m: sum(r[m] for r in runs) / 5 for m in ('rank', 'prob', 'logit', 'top1')}
                rows.append({'k': k, **st})
                print(mode, kind, k, st)
            res['curves'][f'{kind}_{mode}'] = rows
    res['sca_top20'] = {l: [{'subspace': int(i) + 1, 'c': float(order[l][1][i])} for i in order[l][0][:20]]
                        for l in layers}
    save('E2_case', res)


# ------------------------------------------------------------------ E3
def e3_scale(nn, args):
    text, target = 'The cat looks very', ' happy'
    tid = nn.token_id(target)
    layers = default_layers(nn.n_layers)
    z, logits = nn.capture(text, layers)
    # the single highest-contribution subspace among the layers (paper used L16 SP7 of GPT2-Medium)
    best = max(((float(nn.sca(z[l], l, tid)[2].max()), l, int(nn.sca(z[l], l, tid)[2].argmax())) for l in layers))
    c, layer, i = best
    if args.scale_layer is not None:
        layer, i = args.scale_layer, args.scale_sub - 1
        c = float(nn.sca(z[layer], layer, tid)[2][i])
    res = {'layer': layer, 'subspace': i + 1, 'contribution': c,
           'effector': nn.interpret(layer, 'down', [i], k=20)[0], 'alphas': {}}
    for a in [-8, -4, -2, -1, 0, 1, 2, 4, 8]:
        f = nn.scale_fn(layer, i, a)
        lens = nn.W_U @ f(z[layer][None])[0]          # logit lens of the modified MLP output (official code)
        lg = nn.run_with(text, {layer: f})
        res['alphas'][a] = {'mlp_lens_top15': nn.top_tokens(lens, 15), 'model_top15': nn.top_tokens(lg, 15),
                            'target': nn.target_stats(lg, tid)}
        print(a, [t for t, _ in res['alphas'][a]['mlp_lens_top15'][:8]], res['alphas'][a]['target'])
    save('E3_scale', res)


# ------------------------------------------------------------------ E4
def e4_gene(nn, args):
    layers = default_layers(nn.n_layers)
    prefixes = [p for p, _ in load_pairs('pos_divprompt_target.json')]
    data = []
    for p in prefixes:
        _, lg = nn.capture(p, [])
        data.append((p, int(lg.argmax())))
    res = {'n': len(data), 'targets': [(p, nn.tok.decode([t])) for p, t in data], 'curves': {}}
    acc = {f'{kind}_{mode}': {k: [] for k in KS} for kind in ('topk', 'random') for mode in ('gene', 'abla')}
    for n, (p, tid) in enumerate(data):
        _, order = pathway(nn, p, tid, layers)
        for mode in ('gene', 'abla'):
            for k in KS:
                acc[f'topk_{mode}'][k].append(nn.target_stats(intervene(nn, p, tid, layers, order, k, mode), tid))
                acc[f'random_{mode}'][k].append(nn.target_stats(intervene(nn, p, tid, layers, order, k, mode, n), tid))
        print(n, p, '->', repr(nn.tok.decode([tid])))
    for key, per_k in acc.items():
        res['curves'][key] = [{'k': k, 'mean_prob': sum(s['prob'] for s in v) / len(v),
                               'mean_rank': sum(s['rank'] for s in v) / len(v),
                               'median_rank': sorted(s['rank'] for s in v)[len(v) // 2],
                               'top1_acc': sum(s['top1'] for s in v) / len(v)} for k, v in per_k.items()]
        print(key, [(r['k'], round(r['top1_acc'], 2), round(r['mean_prob'], 3)) for r in res['curves'][key]])
    save('E4_gene', res)


# ------------------------------------------------------------------ E5
def e5_freq(nn, args):
    layers = default_layers(nn.n_layers)
    res = {}
    for name, fname in (('D_target', 'pos_prompt_divtarget.json'), ('D_prefix', 'pos_divprompt_target.json')):
        counts = {l: Counter() for l in layers}
        pairs = load_pairs(fname)
        for p, t in pairs:
            tid = nn.token_id(t)
            _, order = pathway(nn, p, tid, layers)
            for l in layers:
                counts[l].update(int(i) + 1 for i in order[l][0][:10])
        res[name] = {'n': len(pairs), 'top10_freq': {l: counts[l].most_common(10) for l in layers}}
    # interpret the most frequent subspaces under D_target (paper Table 1 / Tables 4-7)
    res['interpretation'] = {}
    for l in layers:
        idx = [s - 1 for s, _ in res['D_target']['top10_freq'][l][:5]]
        res['interpretation'][l] = nn.interpret(l, 'down', idx, k=20)
    save('E5_freq', res)


# ------------------------------------------------------------------ E6
def e6_anchors(nn, args):
    layers = default_layers(nn.n_layers)
    rows = []
    for text, target in ANCHORS:
        tid = nn.token_id(target)
        logits, order = pathway(nn, text, tid, layers)
        row = {'text': text, 'target': target, 'target_token': nn.tok.decode([tid]),
               'model_top1': nn.tok.decode([int(logits.argmax())]), 'original': nn.target_stats(logits, tid)}
        for k in (5, 10, 20, 50):
            for mode in ('gene', 'abla'):
                row[f'{mode}{k}'] = nn.target_stats(intervene(nn, text, tid, layers, order, k, mode), tid)
                row[f'{mode}{k}_top5'] = [t for t, _ in nn.top_tokens(intervene(nn, text, tid, layers, order, k, mode), 5)]
        rows.append(row)
        print(text, '|', target, row['original']['rank'], row['gene20']['rank'], row['abla20']['rank'])
    save('E6_anchors', rows)


# ------------------------------------------------------------------ E7
def e7_cost(nn, args):
    nn.ascii_mask()  # one-off vocabulary scan, not part of the per-matrix cost
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    res = {}
    mid = default_layers(nn.n_layers)[len(default_layers(nn.n_layers)) // 2]
    for kind, layer in (('down', mid), ('up', mid)):
        nn._svd.clear()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        r = nn.svd(layer, kind)[1].numel()
        nn.interpret(layer, kind, range(r), k=20)
        torch.cuda.synchronize()
        res[f'full_interp_{kind}_L{layer}'] = {'subspaces': r, 'seconds': time.time() - t,
                                               'peak_extra_GB': (torch.cuda.max_memory_allocated() - base) / 2**30}
    nn._svd.clear()
    layers = default_layers(nn.n_layers)
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    tid = nn.token_id(' happy')
    _, order = pathway(nn, 'The cat looks very', tid, layers)           # includes the SVD of 26 matrices
    t_ext = time.time() - t
    for l in layers:
        nn.interpret(l, 'down', order[l][0][:20].tolist(), k=20)
    torch.cuda.synchronize()
    res['pathway_extraction_and_top20_interp'] = {
        'layers': len(layers), 'extraction_seconds': t_ext, 'total_seconds': time.time() - t,
        'peak_extra_GB': (torch.cuda.max_memory_allocated() - base) / 2**30,
        'model_weights_GB': base / 2**30}
    print(res)
    save('E7_cost', res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('exps', nargs='+', choices=['interp', 'case', 'scale', 'gene', 'freq', 'anchors', 'cost'])
    ap.add_argument('--interp_layers', type=int, nargs='+', default=None, help='default: 5 layers spread over the intervened range')
    ap.add_argument('--n_sub', type=int, default=12)
    ap.add_argument('--scale_layer', type=int)
    ap.add_argument('--scale_sub', type=int)
    args = ap.parse_args()
    setup_env()
    nn = NaNA()
    fns = dict(interp=e1_interp, case=e2_case, scale=e3_scale, gene=e4_gene, freq=e5_freq, anchors=e6_anchors, cost=e7_cost)
    for e in args.exps:
        t = time.time()
        print(f'===== {e} =====')
        fns[e](nn, args)
        print(f'===== {e} done in {time.time() - t:.0f}s =====')
