"""Remaining paper experiments (run per model; outputs go to $NANA_RESULTS/P_*.json).

  i4      App. I.4: scale GPT2-Medium L16 SP5 and SP9 (the official repo's manual_interv_info files), plus SP7.
  i3      App. I.3: "The capital of Germany is" with the model's own (wrong) answer and with " Berlin" as targets.
  lstart  App. L:   D_gene reconstruction when the intervened range starts at layers 5, 6, 7 or 8 (GPT2-Medium).
  g2      App. G.2: runtime of pathway extraction (+ interpretation) for k = 1 ... 100, cold and warm SVD cache.

  CUDA_VISIBLE_DEVICES=1 NANA_MODEL=... NANA_RESULTS=results_gpt2_medium python paper_extras.py i4 i3 lstart g2
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

from nana_qwen import NaNA, default_layers
from run_experiments import KS, intervene, load_pairs, pathway

OUT = Path(__file__).resolve().parent / os.environ.get('NANA_RESULTS', 'results')
OFFICIAL = Path(__file__).resolve().parent.parent / 'code' / 'manual_interv_info'


def save(name, obj):
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    print('saved', OUT / f'{name}.json', flush=True)


def i4(nn):
    """Scale single subspaces at layer 16 (indices from the official manual_interv files, 1-based)."""
    text, tid = 'The cat looks very', nn.token_id(' happy')
    subs = sorted({v for f in OFFICIAL.glob('info_c_proj_gpt2-medium_L16SP*.json')
                   for v in json.loads(f.read_text())['16']})
    layer = 16
    z, _ = nn.capture(text, [layer])
    c = nn.sca(z[layer], layer, tid)[2]
    res = {'layer': layer, 'subspaces': {}}
    for s in subs:
        i = s - 1
        entry = {'sca_contribution': float(c[i]), 'sca_rank_in_layer': int((c > c[i]).sum()) + 1,
                 'effector': nn.interpret(layer, 'down', [i], k=15)[0], 'alphas': {}}
        for a in [-32, -16, -8, -4, 0, 4, 8, 16, 32]:
            f = nn.scale_fn(layer, i, a)
            lens = nn.W_U @ f(z[layer][None])[0]
            lg = nn.run_with(text, {layer: f})
            entry['alphas'][a] = {'mlp_lens_top15': nn.top_tokens(lens, 15), 'model_top15': nn.top_tokens(lg, 15),
                                  'happy': nn.target_stats(lg, tid)}
        res['subspaces'][s] = entry
        print('SP', s, 'c', round(float(c[i]), 4), [t for t, _ in entry['effector']['positive'][:8]], '|',
              [t for t, _ in entry['effector']['negative'][:8]], flush=True)
    save('P_I4_scale_SP5_SP9', res)


def i3(nn):
    text = 'The capital of Germany is'
    layers = default_layers(nn.n_layers)
    _, logits = nn.capture(text, [])
    own = int(logits.argmax())
    res = {'text': text, 'model_top10': nn.top_tokens(logits, 10), 'targets': {}}
    for tid in dict.fromkeys([own, nn.token_id(' Frankfurt'), nn.token_id(' Berlin')]):
        logits, order = pathway(nn, text, tid, layers)
        t = {'original': nn.target_stats(logits, tid), 'curves': {}, 'top15': {}}
        for mode in ('gene', 'abla'):
            rows = []
            for k in KS:
                lg = intervene(nn, text, tid, layers, order, k, mode)
                rows.append({'k': k, **nn.target_stats(lg, tid)})
                t['top15'].setdefault(mode, {})[k] = nn.top_tokens(lg, 15)
            t['curves'][mode] = rows
        res['targets'][nn.tok.decode([tid])] = t
        print(repr(nn.tok.decode([tid])), t['original'],
              [(r['k'], r['rank']) for r in t['curves']['gene']], [(r['k'], r['rank']) for r in t['curves']['abla']], flush=True)
    save('P_I3_germany', res)


def lstart(nn):
    prefixes = [p for p, _ in load_pairs('pos_divprompt_target.json')]
    data = [(p, int(nn.capture(p, [])[1].argmax())) for p in prefixes]
    res = {}
    for start in (5, 6, 7, 8):
        layers = list(range(start, nn.n_layers))
        per = {k: [] for k in KS}
        for p, tid in data:
            _, order = pathway(nn, p, tid, layers)
            for k in KS:
                per[k].append(nn.target_stats(intervene(nn, p, tid, layers, order, k, 'gene'), tid))
        res[start] = [{'k': k, 'top1_acc': sum(s['top1'] for s in v) / len(v), 'mean_prob': sum(s['prob'] for s in v) / len(v),
                       'mean_rank': sum(s['rank'] for s in v) / len(v)} for k, v in per.items()]
        print('start', start, [(r['k'], round(r['top1_acc'], 2)) for r in res[start]], flush=True)
    save('P_L_start_layer', res)


def g2(nn):
    layers = default_layers(nn.n_layers)
    text, tid = 'The cat looks very', nn.token_id(' happy')
    nn.ascii_mask()
    rows = []
    for k in (1, 5, 10, 20, 50, 100):
        for cache in ('cold', 'warm'):
            if cache == 'cold':
                nn._svd.clear()
                torch.cuda.empty_cache()
            torch.cuda.synchronize()
            t0 = time.time()
            z, _ = nn.capture(text, layers)
            top = {l: torch.topk(nn.sca(z[l], l, tid)[2], k).indices for l in layers}
            torch.cuda.synchronize()
            t1 = time.time()
            for l in layers:
                nn.interpret(l, 'down', top[l].tolist(), k=20)
            torch.cuda.synchronize()
            rows.append({'k': k, 'svd_cache': cache, 'extraction_s': t1 - t0, 'extraction_plus_interp_s': time.time() - t0})
            print(rows[-1], flush=True)
    save('P_G2_runtime_vs_k', {'layers': len(layers), 'matrix': list(nn.W_down(layers[0]).shape), 'rows': rows})


if __name__ == '__main__':
    nn = NaNA()
    for name in sys.argv[1:]:
        print(f'===== {name} =====', flush=True)
        {'i4': i4, 'i3': i3, 'lstart': lstart, 'g2': g2}[name](nn)
