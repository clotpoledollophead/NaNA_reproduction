# NaNA on Qwen3-4B: a reproduction

This reproduces **"SVD as a Fast Interpretability Method for Transformers"** (Min Xue & Artur Andrzejak, ICML 2026; method name *Native Network Anatomy*, NaNA) on **Qwen3-4B**, and repeats it on **Qwen3-4B-Base** (§3.8). The paper only reports results for the GPT-2 family.

- Paper: [PMLR 306:143063–143121](https://proceedings.mlr.press/v306/xue26a.html) (not included in this repository).
- Official code (GPT-2 only): [github.com/minxue29031/NaNA](https://github.com/minxue29031/NaNA). Its `dataset/` folder (the positive-adjective sets) is read from a clone at `../code/`.
- This port: [nana_qwen.py](nana_qwen.py) (method), [run_experiments.py](run_experiments.py) (E1–E7), [run_extra.py](run_extra.py) (follow-ups), [make_plots.py](make_plots.py). Raw results are in `results/*.json` (Qwen3-4B) and `results_base/*.json` (Qwen3-4B-Base).

**Summary of results**

| Claim in the paper (GPT-2 family) | Qwen3-4B (Base in brackets, §3.8) | Verdict |
|---|---|---|
| Ablating the top-k SCA subspaces destroys the prediction; ablating random ones does not | Ablating top-10 per layer: top-1 accuracy 100% → **0%**, median rank 65. Ablating 10 random subspaces per layer: **91%** [Base: 0% vs 89%] | **Reproduced** |
| A few subspaces are sufficient: top-20 per layer recovers 97–99% top-1 | Top-20: **5%**; top-50: **51%**; top-100: **98%** [Base: 28%, 94%, 100%] | **Partly reproduced.** It takes about 5× more subspaces, and the result is biased toward the target (see §4.1) |
| Only a few subspaces per layer recur across prompts and targets | Yes. SP1 is in the top-10 for 50–90% of samples in most layers | **Reproduced**, but the recurring subspaces are not semantic (§3.4) |
| High-contribution subspaces carry readable semantics, e.g. "positive qualities" | Mostly not readable. A few clear exceptions: *more ↔ less*, *large ↔ low*, *nine ↔ six* [Base: same token lists] | **Not reproduced** |
| Scaling one semantic subspace steers the output (Fig. 4) | No positive-semantics subspace exists to scale. Scaling the top-contribution one only adds noise | **Not reproduced** |
| SCA picks better components than SAEs, transcoders and raw neurons (Fig. 7) | Layer 30: with the paper's selection rule, NaNA's DEUs are the worst of the four (top-1 at most 70%; neurons 88%, SAE 86%, transcoder 82%). When every method may pick by contribution to the target, DEUs still need ~5× more components (§3.9) | **Not reproduced** |
| Training-free and cheap: < 2 min and < 1 GB per projection | 6.6 s and 0.42 GB for all 2,560 subspaces of one projection | **Reproduced** |

---

## 1. Method and port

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

**What changed for Qwen3-4B:**

- **Gated MLP.** Qwen3 computes $`z = \mathrm{silu}(W_\mathrm{gate}x) \odot W_\mathrm{up}x`$. SCA only needs $`z`$, the input of $`W_\mathrm{down}`$, so it carries over unchanged. Both up- and gate-projection detectors are interpreted.
- **Tied embeddings.** Qwen3-4B ties its input and output embeddings, like GPT-2, so $`t^* = W_\mathrm{emb}[\text{target}]`$ is the unembedding row that SCA assumes. The final RMSNorm is ignored, as in the paper.
- **Sizes and layers.** $`d = 2560`$ and $`n = 9728`$, so each layer has 2,560 DEUs (GPT2-XL has 1,600). The model has 36 layers. Interventions cover layers 10–35, the range the paper uses for the 36-layer GPT2-Large.
- **Model.** The checkpoint is `Qwen/Qwen3-4B` in BF16, the post-trained release. It was the one available locally; the paper's GPT-2 models are base models. SVDs and hooked projections run in FP32.

**Correctness checks** ([sanity.py](sanity.py)):
- **SVD:** it reconstructs $`W_\mathrm{down}`$ to $`7\times10^{-4}`$ relative error.
- **SCA:** $`\sum_i c_i`$ equals the MLP's direct contribution to the target logit, $`(W_\mathrm{down}z)\cdot t^*`$. For example, layer 35 gives 12.660 against 12.655.
- **Hooks:** gene with all 2,560 subspaces, or abla with none, reproduces the clean model to within 0.16 logits, which is BF16 noise.

## 2. Data

| Set | Source | Used for |
|---|---|---|
| Case study | "The cat looks very" → " happy" | E2, E3 |
| $`D_\mathrm{gene}`$ | The 100 prefixes of `pos_divprompt_target.json`; target = **Qwen3-4B's own top-1** | E4 |
| $`D_\mathrm{target}`$ | `pos_prompt_divtarget.json` (fixed prefix, 100 positive adjectives) | E5 |
| $`D_\mathrm{prefix}`$ | `pos_divprompt_target.json` (100 prefixes, target " happy") | E5 |
| Anchor cases | The 20 cases of the paper's Table 8 | E6 |

The paper's $`D_\mathrm{gene}`$ is "100 diverse prefixes with the model's top-1 as target", but the file is not in the repository. Its prefixes are rebuilt here from the $`D_\mathrm{prefix}`$ file. For Qwen3-4B, the most common top-1 targets are: happy ×14, tired ×12, cute ×9, healthy ×9, interested ×8, calm ×6.

## 3. Results

### 3.1 Case study: "The cat looks very" → " happy" (paper Fig. 2)

Qwen3-4B's own top-1 here is " tired". " happy" is 4th, at p = 0.071.

![E2](figures/E2_case.png)

| k per layer | 1 | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| Top-k gene: rank | 43,812 | 3,521 | 10,393 | 1,219 | 272 | 40 | **1** (p = 0.98) |
| Top-k abla: rank | 3 | 19 | 178 | 1,161 | 4,730 | 78,204 | 151,914 |
| Random abla: rank (mean of 5) | 4 | 3.4 | 3.2 | 3.4 | 3.4 | 3.4 | 3.0 |

- **Ablation** works as the paper reports. Removing the top-10 subspaces per layer drops " happy" from 4th to 178th. The top-5 tokens become *sick, tired, old, sleepy, cute*: still adjectives, minus "happy". Random ablation does nothing.
- **Reconstruction** does not recover the target with few subspaces. With k ≤ 20, the top predictions are punctuation and newlines: " (", "\n", "/", ' "'. Keeping only k of 2,560 directions in 26 layers removes most of what the MLPs write, and the residual stream breaks down. The target only returns at k = 50–100.

<sub>**Settings:** Qwen3-4B BF16 (`Qwen/Qwen3-4B`) · interventions on the last token at layers 10–35 · top-k = largest signed SCA contribution, chosen per layer from the clean run · random = uniform over all 2,560 subspaces, 5 seeds · 1× A100 80GB</sub>

### 3.2 Generalisation over $`D_\mathrm{gene}`$ (paper Fig. 5)

![E4](figures/E4_gene.png)

| k per layer | 1 | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| Top-k gene: top-1 acc | 0.00 | 0.00 | 0.01 | **0.05** | 0.09 | 0.51 | **0.98** |
| Top-k gene: mean P(target) | 0.000 | 0.000 | 0.002 | 0.016 | 0.054 | 0.209 | 0.760 |
| Top-k abla: top-1 acc | 0.34 | 0.05 | **0.00** | 0.00 | 0.00 | 0.00 | 0.00 |
| Top-k abla: median rank | 2 | 15 | 65 | 587 | 2,841 | 32,404 | 150,432 |
| Random gene: top-1 acc | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Random abla: top-1 acc | 0.98 | 0.90 | 0.91 | 0.86 | 0.87 | 0.79 | 0.61 |

The paper reports 97–99% top-1 accuracy with the top-20 subspaces on every GPT-2 size. Qwen3-4B needs about 100 subspaces per layer for the same accuracy: 3.9% of its 2,560, against 1.3–2.6% of 768–1,600 for GPT-2.

The ablation side matches the paper qualitatively. Removing the top 5–10 subspaces per layer is enough to lose almost every prediction, while removing as many random ones barely matters.

<sub>**Settings:** as §3.1 · 100 prompts · original mean P(target) ≈ 0.19 (random ablation with k = 1 gives 0.196)</sub>

### 3.3 Recurring subspaces ($`D_\mathrm{target}`$, $`D_\mathrm{prefix}`$; paper Fig. 6)

![E5](figures/E5_freq.png)

The concentration the paper describes holds. In most layers, **SP1** (the largest singular direction) is in the per-sample top-10 for 50–100% of samples. In the late layers a few more join it, for example L34 SP2558 and L35 SP2/SP5.

<sub>**Settings:** as §3.1 · per-sample top-10 by SCA, counted over 100 samples per set</sub>

### 3.4 What the subspaces mean (paper Table 1; E1, E5, X3)

Effector top tokens ($`W_\mathrm{emb}u_i`$, ASCII tokens only) for the most frequent subspaces under $`D_\mathrm{target}`$:

| Subspace | + direction (top tokens) | − direction | Readable? |
|---|---|---|---|
| SP1 (most layers) | negativity, rainy, crim, firefight, advertisers, DET | \n, .com, olas, THE, -ever, s | No: the same mixed list in every layer |
| L26 SP7 | higher, greatness, greater, increase, .big | less, zero, smaller, small | **Yes**: more ↔ less |
| L26 SP8 (cosine) | large, huge, massive, enormous, substantial | low, decrease, decreased, smaller, fewer | **Yes**: large ↔ low |
| L31 SP7 | ninety, nine, Nine, ninth | 6, 4, six, fourth | **Yes**: nine ↔ six/four |
| L31 SP23, L33 SP13 | -N, in, N / H, h, ho | G, gl, g / r, R | Partly: single letters |
| L24 SP33 | motivational, shalt, competitive | register, registered, intersect | No |
| L35 SP2 (highest contribution) | A, samo, x, Snap, 1 | <\|endoftext\|>, _iteration, _accessible | No |

The paper's GPT-2 tables report labels such as "positive qualities (High)", "Respect and Worthiness (High)" and "vibrant leisure (High)". None of the frequent Qwen3-4B subspaces for positive-adjective prompts reads that way.

**Two checks of this negative result:**
- **Not an embedding-norm artefact (X3).** The tokens that recur in every list sit anywhere from the 13th to the 99th percentile of embedding norm. Ranking by cosine instead of dot product gives nearly the same lists.
- **No positive-adjective effector anywhere (X2).** Across all 26 × 2,560 effectors, the best match to 30 positive adjectives (happy, glad, pleased, cheerful, …) has a mean z-score of only 1.5. Its top tokens are `_BLOCKS, upt, rated, rating, …`, which is not a semantic direction.

<sub>**Settings:** effector scores $`W_\mathrm{emb}u_i`$ over the 151,936-token vocabulary, both polarities, ASCII tokens only; the paper's code computes this filter but never applies it · X2 scores each effector by the mean z-score (over the vocabulary) of 30 positive adjectives</sub>

### 3.5 Scaling one subspace (paper Fig. 4; E3, X2)

- **Highest-contribution subspace (L35 SP2, c = 8.18).** Positive α only adds punctuation to the layer's logit lens and pushes " happy" from 4th to 526th at α = 8. Negative α produces `<|endoftext|>` and broken bytes. Nothing about positive qualities emerges.
- **Best positive-adjective effector (L13 SP194, from X2).** Scaling by α from −16 to +16 leaves the model's top-8 prediction unchanged: *tired, sick, sad, happy, …*. Its detector barely fires on this prompt.

<sub>**Settings:** $`W + \alpha\sigma_i u_i v_i^\top`$ at one layer, last token only · α ∈ {−16, …, 16}</sub>

### 3.6 Twenty anchor cases (paper Table 8; E6)

Rank of the paper's target token after intervention (1 = top prediction):

![E6](figures/E6_anchors.png)

Selected rows:

| Prompt → target | Qwen top-1 | Original | gene 20 | gene 50 | abla 10 | abla 20 |
|---|---|---|---|---|---|---|
| The capital of Germany is → Berlin | Berlin | 1 | 20 | **1** | 4 | 41 |
| Water boils at 100 degrees → Celsius | Celsius | 1 | 13 | **1** | 10 | 87 |
| The sun rises in the → east | east | 1 | 46 | **1** | 2 | 4 |
| She quickly ran to the → door | door | 1 | 22 | **1** | 64 | 735 |
| Alice gave Bob the book because she → wanted | wanted | 1 | 109 | **1** | 6 | 27 |
| The dogs in the park → are | are | 1 | 3 | 2 | 1 | 3 |
| If I had studied harder, I → would | would | 1 | **1** | **1** | 1 | 3 |
| The movie was thrilling but also → sad | very | 19 | 24 | **1** | 365 | 2,297 |
| John and Mary went to the → church | store | 173 | 175 | 3 | 2,725 | 7,196 |

The full 20-case table is in `results/E6_anchors.json`.

- **At gene 50, 15 of 20 targets become the top prediction,** including targets Qwen did not predict on its own (sad, vote, simplify, sugar, good, didn). This is the "directed pathway" property the paper claims.
- **Ablation is weaker on short syntactic targets.** " are", " would" and "(char" stay near the top at abla 10–20. Factual and semantic targets fall further.

<sub>**Settings:** as §3.1 · targets as in the paper's Table 8 (first token of each target; for case 7 that is Qwen's single token "(char")</sub>

### 3.7 Cost (paper Table 2, Fig. 8; X1)

| | Qwen3-4B (this port) | Paper (GPT-2) |
|---|---|---|
| SVD of one projection | 0.6 s | — |
| SVD + all 2,560 subspaces interpreted, one projection | **6.6 s, +0.42 GB** | < 2 min, < 1 GB |
| Pathway extraction over 26 layers + top-20 interpretation, one prompt | **17 s, +3.4 GB** (26 cached FP32 SVDs) | 8.59 min (GPT2-XL, top-20) |
| Resident model (BF16 + FP32 embedding copy) | 9.0 GB | — |

The efficiency claim holds and scales to a 4B model: no training, seconds per matrix. The pathway timings are not directly comparable, because the official code reloads the model for every layer it interprets, while this port caches the model and the SVDs.

<sub>**Settings:** 1× A100 80GB PCIe, idle · peak memory measured above the resident model</sub>

### 3.8 Qwen3-4B-Base

The same pipeline, unchanged, on the base checkpoint `Qwen/Qwen3-4B-Base`. It has the same architecture and also ties its embeddings. All Base runs used GPU 1, with results in `results_base/` and figures in `figures_base/`.

| $`D_\mathrm{gene}`$, top-1 accuracy | k = 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|
| Top-k gene, Qwen3-4B | 0.01 | 0.05 | 0.09 | 0.51 | 0.98 |
| Top-k gene, **Qwen3-4B-Base** | 0.07 | **0.28** | 0.40 | **0.94** | 1.00 |
| Top-k abla, Qwen3-4B | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Top-k abla, **Qwen3-4B-Base** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Random abla, Qwen3-4B-Base | 0.89 | 0.86 | 0.83 | 0.80 | 0.61 |

![E4 Base](figures_base/E4_gene.png)

- **Reconstruction recovers faster on Base.** Top-20 gives 28% (against 5%) and top-50 gives 94% (against 51%). That is closer to the paper, but still short of its 97–99% at top-20. In the case study, " happy" (Base's 2nd choice) reaches rank 1 at k = 30. With the top-50 kept, 19 of the 20 anchor targets reach rank 1, against 15 for Qwen3-4B.
- **Ablation behaves identically.** Removing the top-10 subspaces per layer gives 0% top-1; removing 10 random ones leaves 89%.
- **The subspaces read the same.** The frequent subspaces and their token lists are almost identical to Qwen3-4B's. For example, SP1 is again *negativity, crim, rainy, …* versus *\n, .com, …* in most layers, and L30 SP7 is again a *twenty* direction. Post-training barely moves the singular directions of $`W_\mathrm{down}`$.
- **Still no positive-semantics subspace.** The best positive-adjective mean z-score of any effector is 1.62 (Qwen3-4B: 1.52). Scaling the best candidate (L30 SP2391) by α from −16 to +16 leaves the top-6 prediction unchanged.
- **Target caveat.** Base's own top-1 is the fill-in blank " ______" for 26 of the 100 $`D_\mathrm{gene}`$ prefixes, so about a quarter of its targets are not adjectives.

<sub>**Settings:** as §3.1–3.7, model `Qwen/Qwen3-4B-Base` (BF16) · sanity checks pass: $`\sum_i c_i`$ matches the direct contribution (layer 35: 41.754 against 41.745); gene with all subspaces is within 0.19 logits of the clean model · 1× A100 80GB (GPU 1)</sub>

### 3.9 Comparison with SAEs and transcoders (paper Fig. 7; X4)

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
- **The proxies' approximation error is real.** The paper's point about it holds. The full transcoder alone drops top-1 to 0.82, and the full SAE to 0.86, while neurons and DEUs reconstruct the layer exactly. That caps protocol A for both proxies. Under B, target-aware selection hides it: the SAE reaches 1.00 even though its full reconstruction gives 0.86, the same target bias as in §4.1.
- **One layer has a narrow range.** Zeroing the whole layer-30 MLP output still leaves 58% top-1, because the other layers compensate. Mean target probability barely moves under protocol A (0.17–0.20 for every method), so top-1 accuracy is the informative metric. The raw target logit is not reliable here, because the final RMSNorm rescales every logit when the residual norm changes; the logit-recovery numbers in the JSON should be read with that in mind.

<sub>**Settings:** Qwen3-4B (BF16), layer 30, last token only, the other layers untouched · $`D_\mathrm{gene}`$ as §3.2 (100 prompts, target = model's own top-1) · transcoder: ReLU, no skip connection, input = MLP input after RMSNorm · SAE: TopK k = 64, 81,920 latents, Adam lr 8.9e-5, batch 4,096, AuxK on latents dead for 10M tokens (0.1% dead at the end), activations scaled to mean norm √d, position 0 skipped · FVU on Pile: 32 × 127 tokens from the start of the validation split (in-sample for the SAE) · random DEU: one fixed draw per k · 1× A100 80GB (GPU 0)</sub>

## 4. Discussion

### 4.1 Why reconstruction needs more subspaces, and a caveat on the metric

- **More directions to share the work.** With 2,560 directions per layer, each prediction is spread over more DEUs than in GPT-2.
- **Reconstruction removes almost all of the MLP output.** Gene keeps only k directions in each of 26 layers. In Qwen3-4B, most of what the MLPs write lies in generic directions; SP1 alone appears for almost every prompt. Removing them corrupts the residual stream (the output becomes " (", "\n") before the target-specific directions can matter.
- **Gene is biased toward the target.** The kept subspaces are chosen *because* they push the target up. At k = 100, mean P(target) is 0.76, against about 0.19 for the unmodified model, and on the case study P(" happy") is 0.98 while the model's own answer is " tired". So "recovery" partly measures selection bias, not only sufficiency. The paper's top-1 numbers are subject to the same bias.
- **Ablation is the cleaner test,** and it reproduces well.

### 4.2 Why the subspaces read less clearly than in GPT-2

- **Generic directions dominate the top contributions.** The largest singular directions (SP1, and SP2/SP5 at layer 35) top the contribution list for nearly every prompt. Their token lists are the same in every layer, which suggests they hold features shared by all inputs rather than semantics.
- **Vocabulary, not post-training.** Qwen3's 152k-token vocabulary is multilingual and heavy on code, which makes raw token lists noisier than GPT-2's 50k English BPE. Post-training is not the cause: Qwen3-4B-Base gives almost the same token lists (§3.8).
- **Semantic directions do exist,** but for other concepts: magnitude (L26 SP7/SP8) and numbers (L31 SP7).

## 5. Deviations and limitations

- **SAE / transcoder comparison at one layer** (§3.9). The transcoder is a public one (163,840 features); the SAE was trained here (81,920 features, 50M tokens) with a single configuration and no tuning. A layer-35 run (the most sensitive layer, see `results/X5_layer_zero_mlp.json`) is in progress.
- **Two checkpoints.** The main results use the post-trained Qwen3-4B; §3.8 repeats everything on Qwen3-4B-Base, which is closer to the paper's GPT-2 setting.
- **$`D_\mathrm{gene}`$ is rebuilt** from the $`D_\mathrm{prefix}`$ prefixes, because the paper's file is not in the repository.
- **Random baseline.** Here it samples uniformly from all 2,560 subspaces, as the paper's text describes. The official script's `--use_random_index` samples only from the saved top-50 SCA list.
- **Readability is judged by eye** from token lists. The paper used an LLM to label directions and assign High/Med/Low levels.
- **One run, greedy.** Random baselines use 5 seeds in E2 and 1 seed per sample in E4.

## 6. Reproduce

Qwen3-4B runs used GPU 0; Qwen3-4B-Base runs used GPU 1:

```bash
cd /workspace/S115065538/NaNA/qwen3
PY=/dataspace/P78123011/miniconda3/envs/py31014/bin/python   # torch 2.7.0, transformers 4.56.1
CUDA_VISIBLE_DEVICES=0 $PY sanity.py
CUDA_VISIBLE_DEVICES=0 $PY run_experiments.py case scale anchors interp freq gene cost   # about 5 min after loading
CUDA_VISIBLE_DEVICES=0 $PY run_extra.py
$PY make_plots.py

# SAE / transcoder comparison (needs ../assets/val.jsonl.zst and ../assets/layer_30.safetensors; zstandard)
CUDA_VISIBLE_DEVICES=0 $PY train_sae.py --layer 30 --tokens 50000000   # ~77 min
CUDA_VISIBLE_DEVICES=0 $PY compare_sae_tc.py --layer 30                 # ~15 min

# Qwen3-4B-Base: same scripts, different model and output folders
export NANA_MODEL=/path/to/Qwen3-4B-Base NANA_RESULTS=results_base NANA_FIGURES=figures_base NANA_LABEL=Qwen3-4B-Base
CUDA_VISIBLE_DEVICES=1 $PY run_experiments.py case scale anchors interp freq gene cost && CUDA_VISIBLE_DEVICES=1 $PY run_extra.py && $PY make_plots.py
```

The model is read offline from the shared Hugging Face cache, `HF_HOME=/workspace/models`.
