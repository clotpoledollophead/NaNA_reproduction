# NaNA on Qwen3-4B-Base: a reproduction

This reproduces **"SVD as a Fast Interpretability Method for Transformers"** (Min Xue & Artur Andrzejak, ICML 2026; method name *Native Network Anatomy*, NaNA) on **Qwen3-4B-Base**. The paper only reports results for the GPT-2 family.

The **main results (§3) use Qwen3-4B-Base.** Like the paper's GPT-2 models, it is a pretrained base model, and it is also the checkpoint where the paper's claims hold best. Every experiment was also run on the post-trained **Qwen3-4B** (§4), which serves as a contrast.

- Paper: [PMLR 306:143063–143121](https://proceedings.mlr.press/v306/xue26a.html) (not included in this repository).
- Official code (GPT-2 only): [github.com/minxue29031/NaNA](https://github.com/minxue29031/NaNA). Its `dataset/` folder (the positive-adjective sets) is read from a clone at `../code/`.
- This port: [nana_qwen.py](nana_qwen.py) (method), [run_experiments.py](run_experiments.py) (E1–E7), [run_extra.py](run_extra.py) (follow-ups), [train_sae.py](train_sae.py) and [compare_sae_tc.py](compare_sae_tc.py) (SAE / transcoder comparison), [make_plots.py](make_plots.py).
- Raw results: `results_base/*.json` (Qwen3-4B-Base) and `results/*.json` (Qwen3-4B). Figures: `figures_base/` and `figures/`.

**Summary**

| Claim in the paper (GPT-2 family) | Qwen3-4B-Base | Qwen3-4B (post-trained) | Verdict |
|---|---|---|---|
| Ablating the top-k SCA subspaces destroys the prediction; ablating random ones does not | Top-10 per layer: top-1 100% → **0%**. 10 random: **89%** | 0% vs 91% | **Reproduced** |
| A few subspaces suffice: top-20 per layer recovers 97–99% top-1 | Top-20: **28%**; top-50: **94%**; top-100: 100% | 5%; 51%; 98% | **Partly reproduced.** It takes about 2.5× more subspaces, and the result is biased toward the target (§5.1) |
| Only a few subspaces per layer recur across prompts and targets | Yes. SP1 is in the per-sample top-10 for 50–90% of prompts in most layers | Same | **Reproduced**, but the recurring subspaces are not semantic |
| High-contribution subspaces carry readable semantics, e.g. "positive qualities" | Mostly unreadable. A few clear ones: *plural nouns*, *nine ↔ six/four*, *four ↔ five* | Same token lists | **Not reproduced** |
| Scaling one semantic subspace steers the output (Fig. 4) | No positive-semantics subspace exists. Scaling the top contributor steers *format*: −α gives adjectives, +α gives a fill-in blank `______` | Scaling only adds noise | **Not reproduced** for semantics |
| SCA picks better components than SAEs, transcoders and raw neurons (Fig. 7) | Running (GPU 1, §3.8) | DEUs are worst under the paper's protocol, and need ~5× more components under a fair one | **Not reproduced** on Qwen3-4B |
| Training-free and cheap: < 2 min and < 1 GB per projection | 6.7 s and 0.42 GB for all 2,560 subspaces of one projection | Same | **Reproduced** |

---

## 1. Paper vs this reproduction

### 1.1 Setup

| | Paper | This reproduction |
|---|---|---|
| Models | GPT-2, -Medium, -Large, -XL (124M–1.5B), all base models | **Qwen3-4B-Base** (main) and Qwen3-4B (post-trained) |
| MLP | GELU: $`W_\mathrm{down}\,\mathrm{gelu}(W_\mathrm{up}x)`$ | Gated SiLU: $`W_\mathrm{down}(\mathrm{silu}(W_\mathrm{gate}x)\odot W_\mathrm{up}x)`$ |
| Width $`d`$ / MLP dim $`n`$ / DEUs per layer | 768–1,600 / 3,072–6,400 / 768–1,600 | 2,560 / 9,728 / 2,560 |
| Layers intervened | 4–11, 7–23, 10–35, 12–47 (from ~28% depth) | 10–35 of 36 (as for GPT2-Large) |
| Vocabulary | 50k English BPE | 152k, multilingual and code-heavy |
| Embeddings | Tied | Tied (SCA's $`t^*`$ is the unembedding row in both) |
| $`D_\mathrm{gene}`$ | 100 prefixes, target = model's top-1 (file not released) | The 100 $`D_\mathrm{prefix}`$ prefixes, target = model's top-1 |
| $`D_\mathrm{target}`$, $`D_\mathrm{prefix}`$, 20 anchor cases | From the paper / official repository | Same files and cases |
| SAE baseline | Public GPT-2 MLP-output SAE (768 × 24,576) | TopK SAE trained here (2,560 × 81,920, 50M Pile tokens) |
| Transcoder baseline | Public GPT-2 transcoder (768 × 24,576) | Public Qwen3-4B transcoder (2,560 × 163,840) |
| Reading a direction's meaning | An LLM labels token lists (High/Med/Low) | Token lists read by eye; cosine variant as a check |

### 1.2 Results side by side

| Experiment | Paper (GPT-2) | Qwen3-4B-Base | Qwen3-4B |
|---|---|---|---|
| Case study, reconstruction (Fig. 2/3) | Top-5 restores " happy" | " happy" reaches rank 1 at k = 30 | At k = 100 |
| Case study, ablation | Top-10 removes " happy" from the top tier | Rank 2 → 62 (k = 10) → 273 (k = 20) | Rank 4 → 178 → 1,161 |
| $`D_\mathrm{gene}`$ reconstruction, top-1 at k = 20 (Fig. 5) | 97–99% | 28% (94% at k = 50) | 5% (51% at k = 50) |
| $`D_\mathrm{gene}`$ ablation, top-1 at k = 10 | Catastrophic drop | 0% (random: 89%) | 0% (random: 91%) |
| Recurring subspaces (Fig. 6) | A few per layer | A few per layer, dominated by SP1 | Same |
| Semantic labels of frequent subspaces (Table 1) | Mostly High: "positive qualities", "respect and worthiness" | Mostly unreadable | Same |
| Steering one subspace (Fig. 4) | L16 SP7 pushes toward *happy, strong, healthy* | Top contributor steers format (adjective ↔ blank) | No effect beyond noise |
| Anchor cases recovered at top-50 (Table 8) | Shown as figures | 19 of 20 | 15 of 20 |
| Fig. 7 (one layer, vs SAE / transcoder / neurons) | SCA best; SAE and transcoder saturate past k = 60 | Running | DEUs worst under the paper's protocol |
| Cost, one projection (Table 2) | < 2 min, < 1 GB (GPT-2) | 6.7 s, 0.42 GB | Same |
| Pathway extraction + top-20 interpretation (Fig. 8) | 8.59 min (GPT2-XL) | 17 s (26 layers, cached SVDs) | Same |

### 1.3 What agrees and what does not

**What holds:**
- **Necessity.** Removing the few subspaces SCA ranks highest destroys the prediction, and removing as many random ones does not. This holds on both checkpoints, as in the paper.
- **Concentration.** Only a handful of subspaces recur across prompts.
- **Cost.** NaNA is training-free and takes seconds per matrix, even at 4B parameters.
- **Proxy error.** The paper argues that SAEs and transcoders are lossy proxies. On Qwen3-4B, replacing one layer with the full transcoder or the full SAE already costs 14–18 points of top-1 accuracy.

**What is weaker:**
- **Sufficiency.** Qwen needs 50 subspaces per layer, not 20, to recover the prediction. Part of the recovery is target bias by construction (§5.1).

**What does not hold:**
- **Readability.** The recurring subspaces are generic directions with no readable meaning; the semantic ones that exist (numbers, plurals) are not the ones driving the positive-adjective prompts.
- **Steering.** No subspace steers toward positive semantics.
- **Fig. 7 (post-trained model).** SVD components are not better than raw neurons, SAEs or transcoders for recovering a prediction.

**Why Base is closer to the paper:** reconstruction recovers about 2.5× faster on Base. Ablation and readability are the same on both checkpoints, and the singular directions themselves barely change with post-training (§4).

## 2. Method and port

For each MLP down-projection $`W_\mathrm{down} \in \mathbb{R}^{d\times n}`$, with SVD $`W_\mathrm{down} = \sum_i \sigma_i u_i v_i^\top`$:

- **Detector-Effector Unit (DEU)** $`i`$: the detector $`v_i`$ reads the MLP hidden state $`z`$, and the effector $`u_i`$ writes into the residual stream.
- **Subspace Contribution Analysis (SCA)**: for the last-token hidden state $`z`$ and a target token embedding $`t^*`$,

$$
c_i = (\sigma_i v_i^\top z)\,(t^{*\top} u_i).
$$

  The top-$`k`$ subspaces are the $`k`$ largest $`c_i`$, computed separately for each sample and each layer.
- **Interventions** apply to the last token only, at every layer from 10 to 35:
  - *gene* keeps only the top-$`k`$ subspaces;
  - *abla* removes them;
  - *scale* applies $`W + \alpha\sigma_i u_i v_i^\top`$.

  These follow the official `hook_io.py`, which replaces the last-token output of the projection.
- **Interpretation**: an effector is read through its token scores $`W_\mathrm{emb} u_i`$, in both polarities. Detectors of the up- and gate-projections are read the same way, through $`W_\mathrm{emb} v_i`$, with the RMSNorm weight folded into the matrix first.

**What changed for Qwen3:**
- **Gated MLP.** SCA only needs $`z`$, the input of $`W_\mathrm{down}`$, so it carries over unchanged. Both up- and gate-projection detectors are interpreted.
- **Tied embeddings.** Both checkpoints tie their input and output embeddings, like GPT-2, so $`t^* = W_\mathrm{emb}[\text{target}]`$ is the unembedding row that SCA assumes. The final RMSNorm is ignored, as in the paper.
- **Precision.** Models run in BF16; SVDs and the hooked projections run in FP32.

**Correctness checks** ([sanity.py](sanity.py), both checkpoints):
- **SVD:** it reconstructs $`W_\mathrm{down}`$ to $`7\times10^{-4}`$ relative error.
- **SCA:** $`\sum_i c_i`$ equals the MLP's direct contribution to the target logit, $`(W_\mathrm{down}z)\cdot t^*`$. On Base, layer 35 gives 41.754 against 41.745.
- **Hooks:** gene with all 2,560 subspaces, or abla with none, reproduces the clean model to within 0.19 logits, which is BF16 noise.

## 3. Results on Qwen3-4B-Base

The data sets are listed in §1.1. Base's own top-1 targets on $`D_\mathrm{gene}`$ are: happy ×27, ` ______` ×26, cute ×13, tired ×7, healthy ×6. So about a quarter of the targets are a fill-in blank rather than an adjective.

### 3.1 Case study: "The cat looks very" → " happy" (paper Fig. 2/3)

Base's own top-1 here is " cute". " happy" is 2nd, at p = 0.078.

![E2 Base](figures_base/E2_case.png)

| k per layer | 1 | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| Top-k gene: rank | 32,440 | 21,471 | 3,095 | 97 | **1** | 1 | 1 (p = 0.62) |
| Top-k abla: rank | 1 | 11 | 62 | 273 | 1,313 | 10,972 | 147,848 |
| Random abla: rank (mean of 5) | 2.0 | 2.2 | 2.4 | 2.2 | 1.8 | 2.8 | 3.4 |

- **Ablation.** Removing the top-10 subspaces per layer drops " happy" to rank 62. The top predictions become *cute, ______, old, pretty, sick, tired, thin*: still adjectives, minus "happy". Random ablation does nothing.
- **Reconstruction.** With k ≤ 20 the output is junk (*I, A, s, -, \n*). At k = 30, " happy" is rank 1 but at p = 0.002, next to ` ______`. Only at k = 100 does it dominate.

<sub>**Settings:** `Qwen/Qwen3-4B-Base` BF16 · interventions on the last token at layers 10–35 · top-k = largest signed SCA contribution per layer, from the clean run · random = uniform over all 2,560 subspaces, 5 seeds · 1× A100 80GB (GPU 1)</sub>

### 3.2 Generalisation over $`D_\mathrm{gene}`$ (paper Fig. 5)

![E4 Base](figures_base/E4_gene.png)

| k per layer | 1 | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| Top-k gene: top-1 acc | 0.00 | 0.00 | 0.07 | **0.28** | 0.40 | **0.94** | 1.00 |
| Top-k gene: mean P(target) | 0.000 | 0.005 | 0.015 | 0.051 | 0.107 | 0.230 | 0.720 |
| Top-k gene: median rank | 21,843 | 6,915 | 1,647 | 57 | 4 | 1 | 1 |
| Top-k abla: top-1 acc | 0.35 | 0.01 | **0.00** | 0.00 | 0.00 | 0.00 | 0.00 |
| Top-k abla: median rank | 2 | 18 | 78 | 499 | 2,380 | 19,567 | 149,769 |
| Random gene: top-1 acc | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Random abla: top-1 acc | 0.92 | 0.92 | 0.89 | 0.86 | 0.83 | 0.80 | 0.61 |

- **Reconstruction:** the paper reports 97–99% top-1 with the top-20 subspaces. Base reaches 28% with 20 and 94% with 50. That is 2% of its 2,560 subspaces per layer, against 1.3–2.6% of 768–1,600 for GPT-2.
- **Ablation:** this matches the paper. Removing the top 5–10 subspaces per layer loses almost every prediction, while removing as many random ones barely matters.

<sub>**Settings:** as §3.1 · 100 prompts · random gene/abla: one seed per prompt</sub>

### 3.3 Recurring subspaces ($`D_\mathrm{target}`$, $`D_\mathrm{prefix}`$; paper Fig. 6)

![E5 Base](figures_base/E5_freq.png)

The concentration the paper describes holds. Under $`D_\mathrm{target}`$, **SP1** (the largest singular direction) is in the per-sample top-10 for 47–90% of prompts in 21 of the 26 layers. In the late layers a few more join it, such as L34 SP2558 and L35 SP2/SP5/SP6.

<sub>**Settings:** as §3.1 · per-sample top-10 by SCA, counted over 100 samples per set</sub>

### 3.4 What the subspaces mean (paper Table 1; E1, E5, X3)

Effector top tokens ($`W_\mathrm{emb}u_i`$ ranked by cosine, ASCII tokens only):

| Subspace | + direction | − direction | Readable? |
|---|---|---|---|
| SP1 (most layers; most frequent) | negativity, unbelie, crim, rainy, chol, advertisers | \n, 't, the, THE, .com, .getElementById | No: the same mixed list in every layer |
| L26 SP7 (frequent) | cells, foods, items, entities, objects, animals, buildings | _equiv, aesthetic, .LENGTH, bbc | **Yes**: plural common nouns |
| L31 SP7 | nine, ninety, Nine, 9, -nine | 6, 4, six, SIX, four, fourth | **Yes**: nine ↔ six/four |
| L31 SP5 | four, Four, forty, fourth, seven | 5, five, cinco, Five | **Yes**: four ↔ five |
| L20 SP17 (frequent) | privileged, customizable, very, extremely | Om, ba, tastes, .documentElement | Partly: intensifiers |
| L24 SP33 (frequent) | (register, Register, _reserve | Cleanup, puts, _pdf, sturdy | No |
| L35 SP2 (highest contribution) | A, 1, 2, I, x, E | .didReceiveMemoryWarning, adaptiveStyles | No |

The paper's GPT-2 tables report labels such as "positive qualities (High)", "Respect and Worthiness (High)" and "vibrant leisure (High)". None of the frequent Base subspaces for positive-adjective prompts reads that way. The readable directions encode numbers and noun categories.

**Two checks:**
- **Not an embedding-norm artefact (X3).** Raw dot products and cosine give nearly the same lists. Base embedding norms are tightly spread (median 1.16, 99th percentile 1.39).
- **No positive-adjective effector anywhere (X2).** Across all 26 × 2,560 effectors, the best match to 30 positive adjectives (happy, glad, pleased, cheerful, …) has a mean z-score of only 1.62 (L30 SP2391: *ensuing, consequ, corresponding, same, …*).

<sub>**Settings:** effector scores over the 151,936-token vocabulary, both polarities, ASCII tokens only (the paper's code computes this filter but never applies it) · X2 scores each effector by the mean z-score (over the vocabulary) of 30 positive adjectives</sub>

### 3.5 Scaling one subspace (paper Fig. 4; E3, X2)

The paper amplifies a hand-picked "positive qualities" subspace (GPT2-Medium L16 SP7) and the output turns to *happy, strong, healthy*. Base has no such subspace (§3.4). Two substitutes were tried:

- **The highest-contribution subspace, L35 SP2 (c = 26.6)**, steers the output's **format**:

  | α | Model's top-5 predictions | Rank of " happy" |
  |---|---|---|
  | −4 | pretty, happy, (broken bytes) | 2 |
  | −2 | **happy**, pretty, cute, beautiful, friendly | **1** |
  | 0 | cute, ______, happy, hungry, beautiful | 2 |
  | +2 | ______, __, ____, sad, ____ | 13 |
  | +8 | Vulcan, A, vul, mel, BF | 8,458 |

  Suppressing it removes the fill-in-blank answer and leaves adjectives, so " happy" becomes rank 1. Amplifying it promotes blanks, then junk. That is real steering, but of answer format rather than of a semantic concept, and its effector tokens (*A, 1, 2, I, x*) give no hint of it.
- **The best positive-adjective effector, L30 SP2391:** scaling it by α from −16 to +16 leaves the top-6 prediction unchanged.

<sub>**Settings:** $`W + \alpha\sigma_i u_i v_i^\top`$ at one layer, last token only · logit-lens views of the layer's MLP output are in `results_base/E3_scale.json`</sub>

### 3.6 Twenty anchor cases (paper Table 8; E6)

![E6 Base](figures_base/E6_anchors.png)

Selected rows (rank of the paper's target token; 1 = top prediction):

| Prompt → target | Base top-1 | Original | gene 20 | gene 50 | abla 10 | abla 20 |
|---|---|---|---|---|---|---|
| The capital of Germany is → Berlin | Berlin | 1 | 1 | **1** | 64 | 261 |
| Water boils at 100 degrees → Celsius | Celsius | 1 | 1 | **1** | 47 | 387 |
| The sun rises in the → east | east | 1 | 19 | **1** | 1 | 4 |
| The movie was thrilling but also → sad | a | 4 | 4 | **1** | 153 | 1,159 |
| To solve the equation, one must first → simplify | isolate | 8 | 33 | **1** | 73 | 304 |
| John and Mary went to the → church | store | 392 | 220 | 2 | 5,164 | 9,554 |
| The dogs in the park → are | are | 1 | 1 | 1 | 4 | 32 |
| If I had studied harder, I → would | would | 1 | 21 | 1 | 1 | 5 |
| Code: for char in 'hello': print → (char | (char | 1 | 40 | 1 | 1 | 1 |

The full table is in `results_base/E6_anchors.json`.

- **Reconstruction:** with the top-50 subspaces kept, **19 of the 20** targets become the top prediction, including eight Base did not predict on its own (happy, (, didn, good, vote, of, sad, simplify). This is the "directed pathway" property the paper claims.
- **Ablation:** removing the top-20 sends most targets to rank 100–10,000. Short syntactic or code targets (*are*, *would*, *(char*) barely move.

<sub>**Settings:** as §3.1 · targets as in the paper's Table 8 (first token of each target; for case 7 that is Qwen's single token "(char")</sub>

### 3.7 Cost (paper Table 2, Fig. 8; X1)

| | Qwen3-4B-Base (this port) | Paper (GPT-2) |
|---|---|---|
| SVD of one projection | 0.6 s | — |
| SVD + all 2,560 subspaces interpreted, one projection | **6.7 s, +0.42 GB** | < 2 min, < 1 GB |
| Pathway extraction over 26 layers + top-20 interpretation, one prompt | **17 s, +3.4 GB** (26 cached FP32 SVDs) | 8.59 min (GPT2-XL, top-20) |
| Resident model (BF16 + FP32 embedding copy) | 9.0 GB | — |

The efficiency claim holds at 4B parameters. The pathway timings are not directly comparable, because the official code reloads the model for every layer it interprets, while this port caches the model and the SVDs.

<sub>**Settings:** 1× A100 80GB PCIe, idle · peak memory measured above the resident model</sub>

### 3.8 Comparison with SAEs and transcoders (paper Fig. 7)

**On Base: running.** GPU 1 is training a TopK SAE on Base's layer-30 and layer-35 MLP outputs, then running the same comparison as §4.2. The only public transcoders were trained on the post-trained Qwen3-4B. The run measures their reconstruction error on Base before using them.

## 4. Contrast: post-trained Qwen3-4B

Every experiment of §3 was also run on `Qwen/Qwen3-4B`, with results in `results/` and figures in `figures/`.

### 4.1 Differences from Base

| | Qwen3-4B-Base | Qwen3-4B |
|---|---|---|
| Case study: original rank of " happy" (model's top-1) | 2 (cute) | 4 (tired) |
| Case study: k at which " happy" reaches rank 1 | 30 | 100 |
| $`D_\mathrm{gene}`$ gene top-1 at k = 10 / 20 / 50 / 100 | 0.07 / 0.28 / 0.94 / 1.00 | 0.01 / 0.05 / 0.51 / 0.98 |
| $`D_\mathrm{gene}`$ abla top-1 at k = 10 (random) | 0.00 (0.89) | 0.00 (0.91) |
| Anchor targets at rank 1 with the top-50 kept | 19 / 20 | 15 / 20 |
| Frequent subspaces and their token lists | — | Nearly identical to Base |
| Best positive-adjective effector (mean z) | 1.62 | 1.52 |
| Scaling the top contributor (L35 SP2) | Steers format (adjective ↔ blank) | Adds noise; " happy" 4 → 526 at α = 8 |

![E4](figures/E4_gene.png)

The post-trained model needs about twice as many subspaces to recover its predictions. Its subspaces read the same as Base's, so post-training changes how the subspaces combine, not which directions $`W_\mathrm{down}`$ has.

### 4.2 SAE / transcoder comparison on Qwen3-4B (paper Fig. 7; X4)

The paper reconstructs **one** MLP layer of GPT-2 (layer 10 of 12) from the top-k components of each method, and reports that SCA-selected DEUs recover the target best. Here the same test is run on Qwen3-4B **layer 30**, at the same relative depth (83%).

**Components compared** (last token of each $`D_\mathrm{gene}`$ prompt):

| Method | Components | Source | Reconstruction error (FVU) on Pile / on $`D_\mathrm{gene}`$ |
|---|---|---|---|
| MLP neurons | 9,728 | the model | exact |
| DEU (NaNA) | 2,560 | SVD of $`W_\mathrm{down}`$ | exact |
| Transcoder | 163,840 (≈ 35–41 active) | [mwhanna/qwen3-4b-transcoders](https://huggingface.co/mwhanna/qwen3-4b-transcoders), MLP input → MLP output | 0.35 / 0.56 |
| SAE (TopK, k = 64) | 81,920 | trained here on the layer-30 MLP output ([train_sae.py](train_sae.py)) | 0.22\* / 0.49 |

\*In-sample: the Pile FVU was measured on the first tokens of the validation split, which the SAE was trained on. The $`D_\mathrm{gene}`$ FVU (0.49) is out of sample.

The paper's SAE was a public GPT-2 MLP-output SAE. No public SAE exists for Qwen3-4B, so one was trained here: TopK (Gao et al., 2024), 32× expansion, 50M tokens of the Pile validation split, about 77 min on one A100.

**Two ways of choosing the k components:**
- **A, the paper's protocol.** Each method gets one global set of k components, shared by all 100 prompts. Neurons, SAE and transcoder features are ranked by activation variance across the prompts. DEUs are ranked by how often SCA puts them in a prompt's top-k.
- **B, added here.** Each method picks its own k components per prompt, by direct contribution to the target logit, $`a_j\,(d_j\cdot t^*)`$. This is SCA applied to every basis, so every method gets the same target information.

![X4](figures/X4_sae_tc_L30.png)

Top-1 accuracy on $`D_\mathrm{gene}`$ after replacing layer 30's MLP output with the k-component reconstruction:

| k | 1 | 10 | 50 | 100 | 200 | 1000 |
|---|---|---|---|---|---|---|
| **A** · MLP neurons | 0.66 | 0.71 | 0.74 | 0.79 | 0.86 | 0.86 |
| **A** · DEU (NaNA, SCA frequency) | 0.61 | 0.66 | 0.63 | 0.70 | 0.62 | 0.63 |
| **A** · Transcoder | 0.64 | 0.66 | 0.77 | 0.81 | 0.82 | 0.82 |
| **A** · SAE | 0.66 | 0.71 | 0.77 | 0.85 | 0.86 | 0.86 |
| **A** · Random DEU | 0.59 | 0.58 | 0.62 | 0.58 | 0.58 | 0.74 |
| **B** · MLP neurons | 0.78 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 |
| **B** · DEU (NaNA) | 0.59 | 0.80 | 0.96 | 0.99 | 1.00 | 1.00 |
| **B** · Transcoder | 0.72 | 0.95 | 0.97 | 0.97 | 0.97 | 0.97 |
| **B** · SAE | 0.78 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |

Reference points: unmodified model 1.00; layer-30 MLP output set to zero 0.58; full transcoder 0.82; full SAE 0.86.

**Reading:**
- **The paper's result does not reproduce here.** Under its own protocol, DEUs are the weakest of the four methods and are close to random DEUs. Their top-1 accuracy never exceeds 0.70, while neurons, the SAE and the transcoder reach 0.82–0.88.
- **Giving every method the target information does not reverse it.** Under protocol B, raw neurons, the SAE and the transcoder reach 95–97% with 10 components. DEUs need about 50. The rotation SVD provides does not concentrate the target-relevant output into fewer components than the neuron basis does.
- **The proxies' approximation error is real.** The paper's point about it holds. The full transcoder alone drops top-1 to 0.82, and the full SAE to 0.86, while neurons and DEUs reconstruct the layer exactly. That caps protocol A for both proxies. Under B, target-aware selection hides it: the SAE reaches 1.00 even though its full reconstruction gives 0.86, the same target bias as in §5.1.
- **One layer has a narrow range.** Zeroing the whole layer-30 MLP output still leaves 58% top-1, because the other layers compensate (`results/X5_layer_zero_mlp.json` has every layer). Mean target probability barely moves under protocol A (0.17–0.20 for every method), so top-1 accuracy is the informative metric. The raw target logit is not reliable here, because the final RMSNorm rescales every logit when the residual norm changes; the logit-recovery numbers in the JSON should be read with that in mind.

A layer-35 run (the most sensitive layer, 42% top-1 when its MLP output is zeroed) is in progress on GPU 0.

<sub>**Settings:** Qwen3-4B (BF16), layer 30, last token only, the other layers untouched · $`D_\mathrm{gene}`$ as §3.2 (100 prompts, target = model's own top-1) · transcoder: ReLU, no skip connection, input = MLP input after RMSNorm · SAE: TopK k = 64, 81,920 latents, Adam lr 8.9e-5, batch 4,096, AuxK on latents dead for 10M tokens (0.1% dead at the end), activations scaled to mean norm √d, position 0 skipped · FVU on Pile: 32 × 127 tokens from the start of the validation split (in-sample for the SAE) · random DEU: one fixed draw per k · 1× A100 80GB (GPU 0)</sub>

## 5. Discussion

### 5.1 Why reconstruction needs more subspaces, and a caveat on the metric

- **More directions to share the work.** With 2,560 directions per layer, each prediction is spread over more DEUs than in GPT-2.
- **Reconstruction removes almost all of the MLP output.** Gene keeps only k directions in each of 26 layers. In Qwen3, most of what the MLPs write lies in generic directions; SP1 alone appears for most prompts. Removing them corrupts the residual stream (the output becomes *I, A, s, \n*) before the target-specific directions can matter.
- **Gene is biased toward the target.** The kept subspaces are chosen *because* they push the target up. At k = 100, mean P(target) on Base is 0.72, against about 0.12 for the unmodified model. On the post-trained model, P(" happy") reaches 0.98 although the model's own answer is " tired". So "recovery" partly measures selection bias, not only sufficiency. The paper's top-1 numbers are subject to the same bias.
- **Ablation is the cleaner test,** and it reproduces on both checkpoints.

### 5.2 Why the subspaces read less clearly than in GPT-2

- **Generic directions dominate the top contributions.** The largest singular directions (SP1 in most layers, SP2/SP5 at layer 35) top the contribution list for nearly every prompt. Their token lists are the same in every layer, which suggests they hold features shared by all inputs rather than semantics. On Base, L35 SP2 turns out to control answer *format* (§3.5), which its token list does not reveal.
- **Vocabulary, not post-training.** Qwen3's 152k-token vocabulary is multilingual and heavy on code, which makes raw token lists noisier than GPT-2's 50k English BPE. Post-training is not the cause: both checkpoints give nearly the same lists.
- **Semantic directions do exist,** but for other concepts: noun categories (L26 SP7) and numbers (L31 SP5, SP7).

## 6. Deviations and limitations

- **Two checkpoints.** Base is the main model because it matches the paper's setting; the post-trained model is reported as a contrast (§4).
- **SAE / transcoder comparison.** On Qwen3-4B it covers layer 30 (layer 35 in progress); on Base it is in progress. The transcoder is a public one trained on the post-trained model. The SAEs were trained here with a single configuration and no tuning. The paper's App. J also compares JumpReLU and BatchTopK SAEs; only TopK is used here.
- **$`D_\mathrm{gene}`$ is rebuilt** from the $`D_\mathrm{prefix}`$ prefixes, because the paper's file is not in the repository. On Base, a quarter of the targets are the blank ` ______`.
- **Random baseline.** Here it samples uniformly from all 2,560 subspaces, as the paper's text describes. The official script's `--use_random_index` samples only from the saved top-50 SCA list.
- **Readability is judged by eye** from token lists. The paper used an LLM to label directions and assign High/Med/Low levels (App. K, M).
- **Not yet run:** the paper's App. J tasks (gender pronouns, subject–verb agreement), App. L (starting layer), G.2 (runtime vs k), I.2–I.3, and other model sizes for the scaling figure.
- **One run, greedy.** Random baselines use 5 seeds in §3.1 and one seed per prompt in §3.2.

## 7. Reproduce

Qwen3-4B-Base runs used GPU 1; Qwen3-4B runs used GPU 0:

```bash
cd /workspace/S115065538/NaNA/qwen3
PY=/dataspace/P78123011/miniconda3/envs/py31014/bin/python   # torch 2.7.0, transformers 4.56.1

# Qwen3-4B-Base (main results)
export NANA_MODEL=/path/to/Qwen3-4B-Base NANA_RESULTS=results_base NANA_FIGURES=figures_base NANA_LABEL=Qwen3-4B-Base
export CUDA_VISIBLE_DEVICES=1
$PY sanity.py
$PY run_experiments.py case scale anchors interp freq gene cost   # about 5 min after loading
$PY run_extra.py
$PY make_plots.py

# SAE / transcoder comparison (needs ../assets/val.jsonl.zst and ../assets/layer_<L>.safetensors; zstandard)
NANA_SAE_DIR=assets_sae_base $PY train_sae.py --layer 30 --tokens 50000000   # ~77 min
NANA_SAE_DIR=assets_sae_base $PY compare_sae_tc.py --layer 30                 # ~15 min

# Qwen3-4B (post-trained): the same scripts with the defaults (results/, figures/, assets_sae/)
unset NANA_MODEL NANA_RESULTS NANA_FIGURES NANA_LABEL; export CUDA_VISIBLE_DEVICES=0
$PY run_experiments.py case scale anchors interp freq gene cost && $PY run_extra.py && $PY make_plots.py
```

The post-trained model is read offline from the shared Hugging Face cache (`HF_HOME=/workspace/models`); the Base checkpoint is a local download.
