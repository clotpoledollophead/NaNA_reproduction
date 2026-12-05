"""Follow-ups after the first pass.

  X1 cost       E7 redone: memory measured from a clean base (the first pass measured against a base
                that already held cached SVDs, giving negative numbers).
  X2 posdir     Find the W_down effector most aligned with positive adjectives (the analogue of the
                paper's hand-picked GPT2-Medium L16 SP7 'positive qualities'), then scale it (Fig. 4).
  X3 norms      Diagnostic: are top tokens driven by embedding norm? Compare raw-dot (paper) and
                cosine interpretations for the E5 most-frequent subspaces.
"""
import json
import os
import time
from pathlib import Path

import torch

from nana_qwen import NaNA, default_layers

OUT = Path(__file__).resolve().parent / os.environ.get('NANA_RESULTS', 'results')
POS = [' happy', ' glad', ' pleased', ' cheerful', ' joyful', ' delighted', ' content', ' proud', ' calm', ' relaxed',
       ' healthy', ' strong', ' good', ' great', ' wonderful', ' lovely', ' beautiful', ' cute', ' sweet', ' kind',
       ' friendly', ' gentle', ' bright', ' excited', ' grateful', ' comfortable', ' peaceful', ' confident', ' fine',
       ' nice']


def save(name, obj):
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    print('saved', name)


def x1_cost(nn):
    mid = default_layers(nn.n_layers)[len(default_layers(nn.n_layers)) // 2]
    nn._svd.clear()
    torch.cuda.empty_cache()
    nn.ascii_mask()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    res = {'resident_GB(model bf16 + fp32 embedding copy)': base / 2**30}
    for kind in ('down', 'up'):
        nn._svd.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        r = nn.svd(mid, kind)[1].numel()
        t_svd = time.time() - t
        nn.interpret(mid, kind, range(r), k=20)
        torch.cuda.synchronize()
        res[f'full_interp_{kind}_L{mid}'] = {'subspaces': r, 'svd_seconds': t_svd, 'total_seconds': time.time() - t,
                                          'peak_extra_GB': (torch.cuda.max_memory_allocated() - base) / 2**30}
    nn._svd.clear()
    torch.cuda.empty_cache()
    layers = default_layers(nn.n_layers)
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    tid = nn.token_id(' happy')
    z, _ = nn.capture('The cat looks very', layers)
    order = {l: torch.argsort(nn.sca(z[l], l, tid)[2], descending=True) for l in layers}
    t_ext = time.time() - t
    for l in layers:
        nn.interpret(l, 'down', order[l][:20].tolist(), k=20)
    torch.cuda.synchronize()
    res['pathway_extraction_and_top20_interp'] = {
        'layers': len(layers), 'extraction_seconds_incl_svd': t_ext, 'total_seconds': time.time() - t,
        'peak_extra_GB': (torch.cuda.max_memory_allocated() - base) / 2**30}
    print(json.dumps(res, indent=1))
    save('X1_cost', res)


def x2_posdir(nn):
    layers = default_layers(nn.n_layers)
    pos_ids = torch.tensor([nn.token_id(w) for w in POS], device=nn.device)
    cands = []
    for l in layers:
        U = nn.svd(l)[0]                                   # [d, r]
        S = nn.W_E @ U                                     # [V, r] effector scores
        z = (S - S.mean(0)) / S.std(0)                     # per-subspace z-score over the vocabulary
        zp = z[pos_ids].mean(0)                            # mean z of the positive adjectives
        for sign in (1, -1):
            val, i = torch.topk(sign * zp, 3)
            cands += [(float(v), l, int(j), sign) for v, j in zip(val, i)]
        del S, z
    cands.sort(reverse=True)
    top = cands[:8]
    res = {'candidates': []}
    for score, l, i, sign in top:
        it = nn.interpret(l, 'down', [i], k=15)[0]
        res['candidates'].append({'layer': l, 'subspace': i + 1, 'sign': sign, 'mean_z_positive_adj': score,
                                  'tokens': it['positive' if sign > 0 else 'negative']})
        print(f'L{l} SP{i + 1} sign{sign:+d} z={score:.2f}', [t for t, _ in res['candidates'][-1]['tokens'][:12]])
    # scale the best one, prompt 'The cat looks very'
    _, l, i, sign = top[0]
    text, tid = 'The cat looks very', nn.token_id(' happy')
    z, _ = nn.capture(text, [l])
    c = float(nn.sca(z[l], l, tid)[2][i])
    rank_c = int((nn.sca(z[l], l, tid)[2] > c).sum()) + 1
    res['scaled'] = {'layer': l, 'subspace': i + 1, 'sign': sign, 'sca_contribution': c, 'sca_rank_in_layer': rank_c,
                     'alphas': {}}
    for a in [-16, -8, -4, -2, 0, 2, 4, 8, 16]:
        f = nn.scale_fn(l, i, a)
        lens = nn.W_E @ f(z[l][None])[0]
        lg = nn.run_with(text, {l: f})
        res['scaled']['alphas'][a] = {'mlp_lens_top15': nn.top_tokens(lens, 15), 'model_top15': nn.top_tokens(lg, 15),
                                      'happy': nn.target_stats(lg, tid)}
        print(a, [t for t, _ in res['scaled']['alphas'][a]['mlp_lens_top15'][:8]], '| model',
              [t for t, _ in res['scaled']['alphas'][a]['model_top15'][:8]])
    save('X2_posdir', res)


def x3_norms(nn):
    norms = nn.W_E.norm(dim=1)
    f = json.loads((OUT / 'E5_freq.json').read_text())
    res = {'embedding_norm': {'mean': float(norms.mean()), 'p50': float(norms.median()),
                              'p99': float(norms.quantile(0.99)), 'max': float(norms.max())}}
    # norms of tokens that keep appearing in the raw-dot interpretations
    seen = {}
    for items in f['interpretation'].values():
        for it in items:
            for t, _ in it['positive'][:10] + it['negative'][:10]:
                seen[t] = seen.get(t, 0) + 1
    common = sorted(seen.items(), key=lambda kv: -kv[1])[:15]
    pct = lambda n: float((norms < n).float().mean())  # noqa: E731
    res['most_repeated_tokens'] = []
    for t, cnt in common:
        ids = nn.tok.encode(t, add_special_tokens=False)
        if len(ids) == 1:
            res['most_repeated_tokens'].append({'token': t, 'times': cnt, 'norm': float(norms[ids[0]]),
                                                'norm_percentile': pct(norms[ids[0]])})
    print(json.dumps(res, indent=1, ensure_ascii=False))
    Wn = nn.W_E / norms[:, None]
    res['cosine_interpretation'] = {}
    layers = default_layers(nn.n_layers)
    for l in sorted({layers[round(i * (len(layers) - 1) / 4)] for i in range(5)}):
        U = nn.svd(l)[0]
        idx = [s for s, _ in f['D_target']['top10_freq'][str(l)][:4]]
        rows = []
        for s in idx:
            sc = Wn @ U[:, s - 1]
            rows.append({'subspace': s, 'positive': [t for t, _ in nn.top_tokens(sc, 12, True)],
                         'negative': [t for t, _ in nn.top_tokens(-sc, 12, True)]})
            print(f'L{l} SP{s} cos+', rows[-1]['positive'], '\n        cos-', rows[-1]['negative'])
        res['cosine_interpretation'][l] = rows
    save('X3_norms', res)


if __name__ == '__main__':
    nn = NaNA()
    for fn in (x1_cost, x2_posdir, x3_norms):
        print(f'===== {fn.__name__} =====')
        fn(nn)
