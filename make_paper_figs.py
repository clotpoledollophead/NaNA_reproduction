"""Figures for the remaining paper items (Fig. 3, Fig. 4, App. G.1/Fig. 8, G.2, I.2, I.3, I.4, L) -> figures_paper/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
F = ROOT / 'figures_paper'
F.mkdir(exist_ok=True)
MODELS = {'GPT-2 small': ('results_gpt2_small', 768, 3072), 'GPT2-Medium': ('results_gpt2_medium', 1024, 4096),
          'Qwen3-4B-Base': ('results_base', 2560, 9728), 'Llama-3-8B': ('results_llama3_8b', 4096, 14336)}
COLORS = {'GPT-2 small': '#7a7a7a', 'GPT2-Medium': '#2a6fdb', 'Qwen3-4B-Base': '#2f9e6e', 'Llama-3-8B': '#d1495b'}
POS = {json_t.strip() for json_t in (v['target'] for v in json.loads(
    (ROOT.parent / 'code/dataset/pos_prompt_divtarget.json').read_text()).values())}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def load(folder, name):
    p = ROOT / folder / name
    return json.loads(p.read_text()) if p.exists() else None


def token_grid(ax, columns, col_labels, title, target=None, n=15):
    """columns: list of token lists. Positive adjectives shaded green, the target dark green."""
    ax.set_xlim(0, len(columns))
    ax.set_ylim(n, -1.1)
    ax.axis('off')
    for j, toks in enumerate(columns):
        ax.text(j + 0.5, -0.1, col_labels[j], ha='center', va='bottom', fontsize=8.5, weight='bold')
        for i, t in enumerate(toks[:n]):
            s = t.strip()
            face = '#1e7b52' if target and s == target.strip() else ('#cfe9db' if s in POS else 'white')
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, facecolor=face, edgecolor='#dddddd', lw=0.5))
            ax.text(j + 0.5, i + 0.5, repr(t)[1:-1][:12], ha='center', va='center', fontsize=7.2,
                    color='white' if face == '#1e7b52' else '#222222')
    ax.set_title(title, fontsize=10, loc='left', pad=4)


# ---- Fig. 3: top-15 predictions per k, gene and abla
for label, (folder, _, _) in MODELS.items():
    e2 = load(folder, 'E2_case.json')
    if not e2:
        continue
    ks = [k for k in ('1', '2', '3', '5', '10', '15', '20', '30', '50', '100') if k in e2['top15']['gene']]
    fig, axes = plt.subplots(1, 2, figsize=(1.05 * len(ks) * 2 + 1, 6.2))
    for ax, mode, name in zip(axes, ('gene', 'abla'), ('(a) keep only the top-k subspaces', '(b) remove the top-k subspaces')):
        cols = [[t for t, _ in e2['original_top15']]] + [[t for t, _ in e2['top15'][mode][k]] for k in ks]
        token_grid(ax, cols, ['orig'] + [f'k={k}' for k in ks], name, target=e2['target'])
    fig.suptitle(f'{label} · "The cat looks very" → " happy": top-15 predictions (paper Fig. 3). '
                 'Dark: target; light: positive adjectives', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    fig.savefig(F / f'fig3_{folder}.png', dpi=150)
    plt.close(fig)

# ---- Fig. 4 and App. I.4: logit lens of the scaled layer's MLP output, per alpha
scal = []
for label, (folder, _, _) in MODELS.items():
    e3 = load(folder, 'E3_scale.json')
    if e3:
        scal.append((f'{label} L{e3["layer"]} SP{e3["subspace"]}', e3['alphas'], f'fig4_{folder}.png'))
i4 = load('results_gpt2_medium', 'P_I4_scale_SP5_SP9.json')
if i4:
    for s, entry in i4['subspaces'].items():
        scal.append((f'GPT2-Medium L16 SP{s} (App. I.4)', entry['alphas'], f'figI4_gpt2_medium_SP{s}.png'))
for title, alphas, fname in scal:
    keys = sorted(alphas, key=float)
    fig, ax = plt.subplots(figsize=(1.05 * len(keys) + 1, 6.6))
    token_grid(ax, [[t for t, _ in alphas[a]['mlp_lens_top15']] for a in keys], [f'α={a}' for a in keys],
               f'{title}: logit lens of the modified MLP output (paper Fig. 4)', target=' happy')
    fig.tight_layout()
    fig.savefig(F / fname, dpi=150)
    plt.close(fig)

# ---- App. I.2: which subspace indices make the top-20, per layer
fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=False)
for ax, (label, (folder, d, _)) in zip(axes, MODELS.items()):
    e2 = load(folder, 'E2_case.json')
    if not e2:
        ax.axis('off')
        continue
    for l, rows in e2['sca_top20'].items():
        ax.scatter([int(l)] * len(rows), [r['subspace'] for r in rows], s=[max(4, 60 * r['c'] / max(x['c'] for x in rows)) for r in rows],
                   color=COLORS[label], alpha=0.6, edgecolors='none')
    ax.set_yscale('log')
    ax.set_ylim(0.8, d * 1.2)
    ax.set_xlabel('layer')
    ax.set_title(f'{label} (of {d} per layer)', fontsize=10, loc='left')
axes[0].set_ylabel('subspace index (1 = largest σ)')
fig.suptitle('Top-20 SCA subspaces per layer, "The cat looks very" → " happy" (paper App. I.2); size ∝ contribution',
             x=0.01, ha='left', fontsize=10.5)
fig.tight_layout()
fig.savefig(F / 'figI2_top20_indices.png', dpi=150)
plt.close(fig)

# ---- App. G.1 / Fig. 8: cost vs matrix size; App. G.2: runtime vs k
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for label, (folder, d, n) in MODELS.items():
    x1 = load(folder, 'X1_cost.json')
    if x1:
        size = d * n / 1e6
        tot = sum(v['total_seconds'] for k, v in x1.items() if k.startswith('full_interp_'))
        mem = max(v['peak_extra_GB'] for k, v in x1.items() if k.startswith('full_interp_'))
        axes[0].scatter(size, tot, color=COLORS[label], s=50, zorder=3)
        axes[0].annotate(label, (size, tot), textcoords='offset points', xytext=(5, -10), fontsize=8.5)
        axes[1].scatter(size, mem, color=COLORS[label], s=50, zorder=3)
        axes[1].annotate(label, (size, mem), textcoords='offset points', xytext=(5, -10), fontsize=8.5)
    g2 = load(folder, 'P_G2_runtime_vs_k.json')
    if g2:
        for cache, ls in (('cold', '-'), ('warm', '--')):
            rows = [r for r in g2['rows'] if r['svd_cache'] == cache]
            axes[2].plot([r['k'] for r in rows], [r['extraction_plus_interp_s'] for r in rows], ls, color=COLORS[label],
                         marker='o', ms=3.5, label=f'{label} ({cache} SVD)')
axes[0].set_xlabel('matrix size d × n (millions)')
axes[0].set_ylabel('seconds (all subspaces, W_down + W_up)')
axes[0].set_title('App. G.1: runtime per layer', fontsize=10, loc='left')
axes[1].set_xlabel('matrix size d × n (millions)')
axes[1].set_ylabel('peak extra GPU memory (GB)')
axes[1].set_title('App. G.1: memory per layer', fontsize=10, loc='left')
axes[2].set_xscale('log')
axes[2].set_xlabel('k (top subspaces per layer)')
axes[2].set_ylabel('seconds: pathway + top-k interpretation')
axes[2].set_title('App. G.2: runtime vs k (one prompt, all intervened layers)', fontsize=10, loc='left')
axes[2].legend(frameon=False, fontsize=7.5)
for ax in axes:
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(F / 'figG_cost.png', dpi=150)
plt.close(fig)

# ---- App. I.3: Germany -> Frankfurt / Berlin
i3 = load('results_gpt2_medium', 'P_I3_germany.json')
if i3:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (tok, t), c in zip(i3['targets'].items(), ('#e08a1e', '#2a6fdb', '#2f9e6e')):
        for ax, mode in zip(axes, ('gene', 'abla')):
            rows = t['curves'][mode]
            ax.plot([r['k'] for r in rows], [r['rank'] for r in rows], '-o', color=c, ms=3.5, label=f'target {tok!r} (orig rank {t["original"]["rank"]})')
    for ax, title in zip(axes, ('keep only the top-k', 'remove the top-k')):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('k')
        ax.set_ylabel('target rank (↓)')
        ax.set_title(title, fontsize=10, loc='left')
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle('GPT2-Medium · "The capital of Germany is" (paper App. I.3)', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    fig.savefig(F / 'figI3_germany.png', dpi=150)
    plt.close(fig)

# ---- App. L: start layer
lst = load('results_gpt2_medium', 'P_L_start_layer.json')
if lst:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for (start, rows), c in zip(sorted(lst.items(), key=lambda kv: int(kv[0])), ('#7a7a7a', '#2f9e6e', '#2a6fdb', '#d1495b')):
        for ax, m in zip(axes, ('mean_prob', 'mean_rank', 'top1_acc')):
            ax.plot([r['k'] for r in rows], [r[m] for r in rows], '-o', color=c, ms=3.5, label=f'layers {start}–23')
    for ax, (m, yl) in zip(axes, (('mean_prob', 'mean target probability (↑)'), ('mean_rank', 'mean rank (↓)'), ('top1_acc', 'top-1 accuracy (↑)'))):
        ax.set_xscale('log')
        ax.set_xlabel('k (kept per layer)')
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25)
        if m == 'mean_rank':
            ax.set_yscale('log')
    axes[2].legend(frameon=False, fontsize=8.5)
    fig.suptitle('GPT2-Medium · D_gene reconstruction vs the first intervened layer (paper App. L)', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    fig.savefig(F / 'figL_start_layer.png', dpi=150)
    plt.close(fig)
print('written to', F)
