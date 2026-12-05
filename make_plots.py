"""Figures for README.md from results/*.json (or $NANA_RESULTS)."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path(__file__).resolve().parent / os.environ.get('NANA_RESULTS', 'results')
F = Path(__file__).resolve().parent / os.environ.get('NANA_FIGURES', 'figures')
MODEL = os.environ.get('NANA_LABEL', 'Qwen3-4B')
F.mkdir(exist_ok=True)
STYLE = {'topk_gene': ('#2a6fdb', '-', 'Top-k (gene)'), 'random_gene': ('#2a6fdb', '--', 'Random (gene)'),
         'topk_abla': ('#d1495b', '-', 'Top-k (abla)'), 'random_abla': ('#d1495b', '--', 'Random (abla)')}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25})


def curves(ax, data, metric, ylabel, log=False, orig=None):
    for key, (c, ls, label) in STYLE.items():
        rows = data[key]
        ax.plot([r['k'] for r in rows], [r[metric] for r in rows], ls, color=c, marker='o', ms=3.5, lw=1.8, label=label)
    if orig is not None:
        ax.axhline(orig, color='#555555', lw=1, ls=':', label='Original')
    ax.set_xscale('log')
    if log:
        ax.set_yscale('log')
    ax.set_xlabel('k (subspaces kept / removed per layer, layers 10–35)')
    ax.set_ylabel(ylabel)


e2 = json.loads((R / 'E2_case.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
curves(axes[0], e2['curves'], 'rank', 'Rank of " happy" (↓)', log=True, orig=e2['original']['rank'])
curves(axes[1], e2['curves'], 'prob', 'P(" happy") (↑)', orig=e2['original']['prob'])
axes[1].legend(frameon=False, fontsize=9)
fig.suptitle(f'{MODEL} · "The cat looks very" → " happy" (paper Fig. 2)', x=0.01, ha='left', fontsize=11)
fig.tight_layout()
fig.savefig(F / 'E2_case.png', dpi=160)

e4 = json.loads((R / 'E4_gene.json').read_text())
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
curves(axes[0], e4['curves'], 'top1_acc', 'Top-1 accuracy (↑)')
curves(axes[1], e4['curves'], 'mean_prob', 'Mean target probability (↑)')
curves(axes[2], e4['curves'], 'median_rank', 'Median target rank (↓)', log=True)
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle(f'{MODEL} · D_gene, 100 prefixes, target = model top-1 (paper Fig. 5)', x=0.01, ha='left', fontsize=11)
fig.tight_layout()
fig.savefig(F / 'E4_gene.png', dpi=160)

e5 = json.loads((R / 'E5_freq.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
for ax, name in zip(axes, ('D_target', 'D_prefix')):
    freq = e5[name]['top10_freq']
    layers = sorted(freq, key=int)
    M = np.array([[cnt for _, cnt in freq[l]] for l in layers])
    labels = [[f'SP{s}' for s, _ in freq[l]] for l in layers]
    ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, labels[i][j], ha='center', va='center', fontsize=6.3,
                    color='white' if M[i, j] > 55 else '#222222')
    ax.set_yticks(range(len(layers)), [f'L{l}' for l in layers], fontsize=8)
    ax.set_xticks(range(10), [f'#{j + 1}' for j in range(10)], fontsize=8)
    ax.set_title(f'{name}: subspaces most often in the per-sample top-10 (of 100)', fontsize=10)
    ax.grid(False)
fig.tight_layout()
fig.savefig(F / 'E5_freq.png', dpi=160)
print('figures written to', F)

e6 = json.loads((R / 'E6_anchors.json').read_text())
conds = [('original', 'Original', '#555555', 'o'), ('gene20', 'Top-20 (gene)', '#8fb4f0', 's'),
         ('gene50', 'Top-50 (gene)', '#2a6fdb', 's'), ('abla10', 'Top-10 (abla)', '#f0a3ad', 'D'),
         ('abla20', 'Top-20 (abla)', '#d1495b', 'D')]
fig, ax = plt.subplots(figsize=(10, 7.2))
rows = e6[::-1]
for j, (key, label, color, marker) in enumerate(conds):
    off = (j - 2) * 0.13
    ax.scatter([r[key]['rank'] for r in rows], [i + off for i in range(len(rows))], s=34, color=color,
               marker=marker, label=label, zorder=3, edgecolors='white', linewidths=0.6)
ax.set_xscale('log')
ax.set_yticks(range(len(rows)), [f'{r["text"][:40]} → {r["target"].strip()!r}' for r in rows], fontsize=8.5)
ax.axvline(1, color='#999999', lw=0.8)
ax.set_xlabel('Rank of the target token (1 = top prediction, log scale)')
ax.grid(axis='y', alpha=0)
ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=5)
fig.suptitle(f'{MODEL} · 20 anchor cases (paper Table 8): target rank after intervention, layers 10–35',
             x=0.01, ha='left', fontsize=11)
fig.tight_layout()
fig.savefig(F / 'E6_anchors.png', dpi=160)
print('figures written to', F)

# SAE / transcoder comparison (paper Fig. 7), one figure per layer that has results
CMP = {'MLP neurons': ('#7a7a7a', '-', 'o'), 'DEU (NaNA)': ('#2a6fdb', '-', 's'), 'Transcoder': ('#e08a1e', '-', '^'),
       'SAE (TopK)': ('#2f9e6e', '-', 'D'), 'SAE': ('#2f9e6e', '-', 'D'), 'Random DEU': ('#2a6fdb', '--', '')}
for path in sorted(R.glob('X4_sae_tc_L*.json')):
    x4 = json.loads(path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    titles = {'protocol_A': 'A · paper protocol: one global set (variance / SCA frequency)',
              'protocol_B': 'B · per prompt, top-k by direct contribution to the target'}
    for ax, prot in zip(axes, ('protocol_A', 'protocol_B')):
        for m, rows in x4[prot].items():
            c, ls, mk = CMP[m]
            ax.plot([r['k'] for r in rows], [r['top1_acc'] for r in rows], ls, color=c, marker=mk or None, ms=4,
                    lw=1.8, label=m)
        refs = {}
        for name, ls in (('Full MLP', ':'), ('Zero MLP (lower)', ':'), ('Full Transcoder', '-.'), ('Full SAE (TopK)', '-.'), ('Full SAE', '-.')):
            if name in x4['upper']:
                v = round(x4['upper'][name]['top1_acc'], 3)
                ax.axhline(v, color='#999999', lw=0.9, ls=ls)
                refs.setdefault(v, []).append(name.replace(' (lower)', '').replace(' (TopK)', ''))
        placed = []
        for v in sorted(refs):            # one label per value; nudge labels that would overlap
            y = v if not placed or v - placed[-1] > 0.03 else placed[-1] + 0.03
            placed.append(y)
            ax.text(1.02, y, ' ' + ' = '.join(refs[v]), transform=ax.get_yaxis_transform(), fontsize=7.5,
                    va='center', color='#666666')
        ax.set_xscale('log')
        ax.set_xlabel('k (components kept at this layer)')
        ax.set_title(titles[prot], fontsize=9.5, loc='left')
    axes[0].set_ylabel('Top-1 accuracy on D_gene (↑)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f'{MODEL} · reconstruct layer {x4["layer"]} MLP output from top-k components (paper Fig. 7)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(F / f'X4_sae_tc_L{x4["layer"]}.png', dpi=160)
print('comparison figures written')
