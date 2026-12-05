"""Figures for REPORT.md from results/*.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path(__file__).resolve().parent / 'results'
F = Path(__file__).resolve().parent / 'figures'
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
fig.suptitle('Qwen3-4B · "The cat looks very" → " happy" (paper Fig. 2)', x=0.01, ha='left', fontsize=11)
fig.tight_layout()
fig.savefig(F / 'E2_case.png', dpi=160)

e4 = json.loads((R / 'E4_gene.json').read_text())
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
curves(axes[0], e4['curves'], 'top1_acc', 'Top-1 accuracy (↑)')
curves(axes[1], e4['curves'], 'mean_prob', 'Mean target probability (↑)')
curves(axes[2], e4['curves'], 'median_rank', 'Median target rank (↓)', log=True)
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle('Qwen3-4B · D_gene, 100 prefixes, target = model top-1 (paper Fig. 5)', x=0.01, ha='left', fontsize=11)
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
