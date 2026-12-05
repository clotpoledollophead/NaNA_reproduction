# NaNA on Qwen3-4B-Base: a reproduction

This reproduces **"SVD as a Fast Interpretability Method for Transformers"** (Min Xue & Artur Andrzejak, ICML 2026; method name *Native Network Anatomy*, NaNA) on **Qwen3-4B-Base**. The paper only reports results for the GPT-2 family.

**New to the paper?** §0 explains its method and claims in plain words, and every later section opens with a box saying what the paper claimed for that part.

**The port is validated on the paper's own models first (§1.4):** on GPT-2 small and GPT2-Medium it reproduces the paper's numbers, figures and subspace tables, and it matches the official code. So the differences on Qwen are properties of the model, not of the port.

The **main results (§3) use Qwen3-4B-Base.** Like the paper's GPT-2 models, it is a pretrained base model, and it is also the checkpoint where the paper's claims hold best. Every experiment was also run on the post-trained **Qwen3-4B** (§4), which serves as a contrast. A third model, **Llama-3-8B**, is in §5, and §6 reproduces the paper's remaining figures and appendix items on GPT-2, including Fig. 7 with the paper's own SAE and transcoder.

- Paper: [PMLR 306:143063–143121](https://proceedings.mlr.press/v306/xue26a.html) (not included in this repository).
- Official code (GPT-2 only): [github.com/minxue29031/NaNA](https://github.com/minxue29031/NaNA). Its `dataset/` folder (the positive-adjective sets) is read from a clone at `../code/`.
- This port: [nana_qwen.py](nana_qwen.py) (method), [run_experiments.py](run_experiments.py) (E1–E7), [run_extra.py](run_extra.py) (follow-ups), [train_sae.py](train_sae.py) and [compare_sae_tc.py](compare_sae_tc.py) (SAE / transcoder comparison), [make_plots.py](make_plots.py).
- Raw results: `results_base/` (Qwen3-4B-Base), `results/` (Qwen3-4B), `results_llama3_8b/`, `results_gpt2_small/` and `results_gpt2_medium/`. Figures: `figures_base/`, `figures/`, `figures_llama3_8b/`, `figures_gpt2_small/`, `figures_gpt2_medium/`, `figures_paper/`.

## 0. The paper in plain words

*Read this first if you have not read the paper. Every later section starts with a box saying what the paper claimed for that part.*

**The question.** A language model such as GPT-2 predicts the next word. Each of its layers has an attention block and an **MLP block**. The MLP block is two weight matrices: $`W_\mathrm{up}`$ reads the model's current internal state, and $`W_\mathrm{down}`$ writes a correction back into that state (the *residual stream*). Interpretability research asks which internal pieces cause a given prediction, and what each piece means.

**The usual answer, and its cost.** The popular tools, **sparse autoencoders (SAEs)** and **transcoders**, train a *second* network that rewrites the MLP's activity as a sparse list of "features", each hopefully meaning one thing. That takes hours of training on millions of words, and the features describe an approximation of the model, not the model itself.

**The paper's idea: no training, just split the real weights.** Any matrix can be written exactly as a sum of simple rank-1 pieces with the **singular value decomposition (SVD)**:

$$
W_\mathrm{down} = \sum_i \sigma_i\, u_i v_i^\top .
$$

The paper calls each piece a **Detector-Effector Unit (DEU)**, and numbers them SP1, SP2, … from the strongest ($`\sigma_1`$ largest) down. A piece has three parts:
- a **detector** $`v_i`$, which measures how much the incoming activity contains one particular pattern;
- a **gain** $`\sigma_i`$;
- an **effector** $`u_i`$, the direction the piece writes into the model's state.

**Reading a piece.** Compare the effector with the embedding of every word in the vocabulary. The words it lines up with best say what it promotes. For example, GPT2-Medium's layer-16 SP7 lines up with *excellent, superb, brilliant*, so the paper labels it "positive qualities".

**Finding the pieces behind a prediction: Subspace Contribution Analysis (SCA).** Take a prompt ("The cat looks very") and a target word (" happy"). For each piece, multiply two numbers:
- how strongly its detector fires on this prompt;
- how well its effector points at the target word.

The product $`c_i`$ is exactly that piece's direct push on the target's score, and the pieces with the largest $`c_i`$ form the **pathway** for that prediction.

**The tests the paper runs** on a pathway, at the last word of the prompt, in the middle-to-late layers:

| Test | What is done | What would support the paper |
|---|---|---|
| **Reconstruction ("gene")** | Keep only the top-k pieces of each $`W_\mathrm{down}`$; drop the rest | The prediction survives with small k (*sufficiency*) |
| **Ablation ("abla")** | Remove only the top-k pieces | The prediction breaks (*necessity*), but not when k *random* pieces are removed |
| **Scaling** | Multiply one piece by $`1+\alpha`$ | The output shifts toward that piece's meaning |

**What the paper claims, on GPT-2 small, Medium, Large and XL:**
1. **Few pieces suffice and are necessary.** Keeping the top-20 per layer recovers the model's own prediction 97–99% of the time; removing them breaks it.
2. **The same few pieces recur** across many prompts about the same concept.
3. **Pieces have readable meanings**, e.g. "positive qualities", "government deaths".
4. **Scaling one piece steers the output** toward its meaning.
5. **SCA picks better pieces than SAEs, transcoders or raw neurons** at recovering a prediction.
6. **It is cheap:** under 2 minutes and 1 GB per matrix, with no training.

**Terms used below:**

| Term | Meaning |
|---|---|
| k | How many pieces are kept or removed per layer |
| Top-1 accuracy | Fraction of prompts where the model's first choice is the target word |
| Rank | The target's position in the model's ranking of the vocabulary (1 = first choice) |
| $`D_\mathrm{gene}`$ | 100 prompts like "The dog seems very"; the target is whatever the model itself predicts |
| $`D_\mathrm{target}`$, $`D_\mathrm{prefix}`$ | One prompt with 100 different positive adjectives as targets; 100 different prompts with " happy" as the target |
| Anchor cases | 20 hand-picked prompts covering grammar, facts, code and meaning (paper's Table 8) |
| Base / post-trained | A model straight after pretraining (like GPT-2) / after further chat and instruction training |
| FVU | Fraction of variance unexplained: how badly an SAE or transcoder reconstructs the real activity (0 = perfectly) |
| Logit lens | Reading an internal vector by comparing it with every word's embedding |

---

## Summary of findings

Each row is one of the paper's claims (§0), and what happened when it was tested here.

| Claim in the paper (GPT-2 family) | Qwen3-4B-Base | Qwen3-4B (post-trained) | Verdict |
|---|---|---|---|
| Ablating the top-k SCA subspaces destroys the prediction; ablating random ones does not | Top-10 per layer: top-1 100% → **0%**. 10 random: **89%** | 0% vs 91% | **Reproduced** |
| A few subspaces suffice: top-20 per layer recovers 97–99% top-1 | Top-20: **28%**; top-50: **94%**; top-100: 100% | 5%; 51%; 98% | **Partly reproduced.** It takes about 2.5× more subspaces, and the result is biased toward the target (§7.1) |
| Only a few subspaces per layer recur across prompts and targets | Yes. SP1 is in the per-sample top-10 for 50–90% of prompts in most layers | Same | **Reproduced**, but the recurring subspaces are not semantic |
| High-contribution subspaces carry readable semantics, e.g. "positive qualities" | Mostly unreadable. A few clear ones: *plural nouns*, *nine ↔ six/four*, *four ↔ five* | Same token lists | **Not reproduced** |
| Scaling one semantic subspace steers the output (Fig. 4) | No positive-semantics subspace exists. Scaling the top contributor steers *format*: −α gives adjectives, +α gives a fill-in blank `______` | Scaling only adds noise | **Not reproduced** for semantics |
| SCA picks better components than SAEs, transcoders and raw neurons (Fig. 7) | Layer 30: DEUs best for k ≤ 10 under the paper's protocol (0.73 vs ≤ 0.72), then fall behind. Under the fair protocol they match neurons only at k ≈ 30–100 (§3.8) | Layer 30: DEUs worst under the paper's protocol, ~5× more components under a fair one. Layer 35: DEUs beat the transcoder and match raw neurons under the fair protocol, but lose to neurons and the SAE under the paper's | **Not reproduced** as stated. On GPT-2 small with the paper's own SAE and transcoder (§6.1), proxy saturation reproduces, but the transcoder, not SCA, has the best rank. SCA's subspaces are the best basis only with target-aware selection, and only on GPT-2 |
| Training-free and cheap: < 2 min and < 1 GB per projection | 6.7 s and 0.42 GB for all 2,560 subspaces of one projection | Same | **Reproduced** |

---

## 1. Paper vs this reproduction

### 1.1 Setup

> **What the paper used.** Four sizes of GPT-2 (124M to 1.5B parameters), all base models with a 50k-token English vocabulary. Interventions cover the middle-to-late layers, from about 28% of the depth onward. The baselines are public SAEs and transcoders trained for GPT-2. A separate LLM read each piece's word list and gave it a label and a High/Med/Low interpretability grade.
>
> This table lists how the reproduction differs, because each difference could explain a different result.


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

> **How to read this.** One row per experiment. The "Paper" column is what the paper reports for GPT-2; the next two columns are what the same experiment gives on Qwen3. The sections in §3 explain each row.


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
| Fig. 7 (one layer, vs SAE / transcoder / neurons) | SCA best; SAE and transcoder saturate past k = 60 | L30: DEUs best only for k ≤ 10 (paper's protocol). Proxies saturate (0.86–0.96) | L30: DEUs worst. L35: SAE and transcoder saturate (0.72, 0.48); DEUs below neurons and SAE under the paper's protocol, level with neurons under a fair one |
| Cost, one projection (Table 2) | < 2 min, < 1 GB (GPT-2) | 6.7 s, 0.42 GB | Same |
| Pathway extraction + top-20 interpretation (Fig. 8) | 8.59 min (GPT2-XL) | 17 s (26 layers, cached SVDs) | Same |

### 1.3 What agrees and what does not

> **The paper's six claims** (§0): few pieces suffice and are necessary; the same pieces recur; pieces are readable; scaling steers; SCA beats SAEs and transcoders; it is cheap. This section sorts them by how well they survive on Qwen3.


**What holds:**
- **Necessity.** Removing the few subspaces SCA ranks highest destroys the prediction, and removing as many random ones does not. This holds on both checkpoints, as in the paper.
- **Concentration.** Only a handful of subspaces recur across prompts.
- **Cost.** NaNA is training-free and takes seconds per matrix, even at 4B parameters.
- **Proxy error.** The paper argues that SAEs and transcoders are lossy proxies. On Qwen3-4B, replacing one layer with the full transcoder or the full SAE already costs 14–18 points of top-1 accuracy.

**What is weaker:**
- **Sufficiency.** Qwen needs 50 subspaces per layer, not 20, to recover the prediction. Part of the recovery is target bias by construction (§7.1).

**What does not hold:**
- **Readability.** The recurring subspaces are generic directions with no readable meaning; the semantic ones that exist (numbers, plurals) are not the ones driving the positive-adjective prompts.
- **Steering.** No subspace steers toward positive semantics.
- **Fig. 7.** On both checkpoints, SVD components are not better than raw neurons for recovering a prediction, except on Base at layer 30 for very small k under the paper's protocol. They beat the SAE and transcoder only where those proxies are poor reconstructions (layer 35), which is the saturation the paper reports.

**Why the paper's claims weaken on Qwen:** not because of the port. The same code reproduces the paper on GPT-2 (§1.4).

**Why Base is closer to the paper:** reconstruction recovers about 2.5× faster on Base. Ablation and readability are the same on both checkpoints, and the singular directions themselves barely change with post-training (§4).

### 1.4 Validation: the port reproduces the paper on GPT-2

> **Why this section exists.** A failed reproduction can mean the claim is wrong, or that the reimplementation is wrong. To tell these apart, the code used for Qwen was first run on the paper's own GPT-2 models and compared with the paper's figures and with the authors' code. If it matches there, differences on Qwen come from the model.


The same scripts, unchanged except for the architecture adapter (Conv1D, GELU MLP, LayerNorm; FP32 as in the official code), were run on GPT-2 small and GPT2-Medium, the paper's own models. Interventions use the paper's layer ranges (4–11 and 7–23). Results are in `results_gpt2_small/` and `results_gpt2_medium/`.

| Paper result | Paper | GPT2-Medium (this port) | GPT-2 small (this port) |
|---|---|---|---|
| $`D_\mathrm{gene}`$, top-1 with the top-20 subspaces kept (Fig. 5) | 97–99% | **100%** (99% at k = 10) | **99%** (97% at k = 15) |
| $`D_\mathrm{gene}`$, top-1 with the top-10 removed | Collapses | 4% (random: 82%) | 2% (random: 86%) |
| Case study: top-5 kept restores " happy" (Fig. 3a) | Yes | Yes, rank 1; next *cute, sad, good, comfortable, adorable* | Yes, rank 1; next *very, bright, good, cute* |
| Case study: top-10 removed gives *much, similar, different* (Fig. 3b) | Yes | ***much, similar, different**, tired, cute* | ***much, similar**, young, like, **different*** |
| Anchor targets at rank 1 with the top-20 kept | — | 20 / 20 | 20 / 20 |
| Most frequent subspaces, layers 14 and 16 (Fig. 6, Table 1) | L14: SP13, 2, 74, 3, 10 · L16: SP7, 12, 2, 3 | **L14: SP13, 2, 74, 3, 10 · L16: SP7, 12, 2, 3** | — |
| Scaling L16 SP7, α = +8: logit lens of the MLP output (Fig. 4) | *happy, strong, healthy* | ***happy, strong**, good, **healthy**, eager* | — |
| Scaling L16 SP7, α < 0 | *file, resident, the, or* | *-, ",", or, **file, the, resident*** | — |
| One projection fully interpreted (Table 2) | < 2 min, < 1 GB | 8.3 s, +0.05 GB | — |

![E4 GPT2-Medium](figures_gpt2_medium/E4_gene.png)

**Table 1 on GPT2-Medium**, the paper's labels next to this port's top effector tokens. The paper's two columns are the two signs of the singular vector, and SVD can flip a sign, so some rows match with the columns swapped.

| Subspace | Paper: + / − | This port: one direction | This port: the other |
|---|---|---|---|
| L14 SP13 | null / *vibrant leisure* | urers, backer, iver | plent, leisure, **bustling, sunny**, midday |
| L14 SP3 | *electricity concepts* / *mental states* | performance, **electrical**, patented | nodd, **obser, perspect, psychiat** |
| L14 SP10 | *Positive Excellence* / *Measurement and Time* | **inspiring, transformative, excellence, innovative** | **meters**, slips, absent, wait |
| L16 SP7 | *Government Deaths* / *positive qualities* | **excellent, superb, brilliant, fantastic** | **Times, gov, Deaths**, issued, Registrar |
| L16 SP12 | *Respect and Worthiness* / *Numbers and Quantities* | **twelve, six, two, sixteen** | **respected**, thriving, **favorably** |
| L16 SP3 | *Observation and Critique* / *electric devices* | **mobile, portable, electric** | **obser, dissatisf, notice** |

**Against the official code** ([github.com/minxue29031/NaNA](https://github.com/minxue29031/NaNA), run unmodified on GPT2-Medium for the case study):
- **Same subspaces.** The SCA top-5 and top-10 sets are identical in all 17 layers; the top-20 sets in 14 of 17, where near-tied subspaces swap order. Contribution values differ by a median 0.2% (CPU vs GPU numerics).
- **Same predictions.** After reconstruction or ablation at k = 5, 10 and 20, the top-15 predictions are identical except for one adjacent swap at ranks 13–14, in two of the six runs.

**One quirk, shared with the official code:** its intervention hooks leave out the down-projection's bias. On GPT-2 this shifts the logits by about 5 even when all subspaces are kept. Qwen3's MLPs have no bias, so it does not arise there.

<sub>**Settings:** `openai-community/gpt2` and `gpt2-medium`, FP32 · same data sets and scripts as §3 · $`D_\mathrm{gene}`$ targets are each model's own top-1 · official code run from its repository with `run_circuit.py` (top-50, DeEf, layers 7–23) and `run_modify.py --modify_type rebuild --use_full_residual` · 1× A100 80GB (GPU 0 and 1)</sub>

## 2. Method and port

> **What the paper defines.** The paper decomposes each MLP's down-projection with SVD into Detector-Effector Units (§0). It ranks them for a given prediction with SCA, and tests them by keeping, removing or scaling them at the last token of the prompt. It works only on the down-projection for the causal tests; the up-projection is used only to read what patterns detectors respond to.
>
> This section states the same method in formulas, and what had to change for Qwen3's different MLP design.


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

> **The paper's main experiments,** run here on Qwen3-4B-Base, a pretrained model like the paper's GPT-2. Each subsection names the paper figure or table it reproduces.


The data sets are listed in §1.1. Base's own top-1 targets on $`D_\mathrm{gene}`$ are: happy ×27, ` ______` ×26, cute ×13, tired ×7, healthy ×6. So about a quarter of the targets are a fill-in blank rather than an adjective.

### 3.1 Case study: "The cat looks very" → " happy" (paper Fig. 2/3)

> **What the paper claims (Fig. 2, 3).** On GPT2-Medium, the prompt "The cat looks very" predicts " happy".
> - **Keeping** only the top-5 pathway pieces in layers 7–23 is enough to bring " happy" back. As more are kept, the next predictions fill with positive adjectives (*pleased, comfortable, good*).
> - **Removing** the top-10 knocks " happy" out of the top predictions, which turn into generic words (*much, similar, different*).
> - **Random pieces,** kept or removed, do nothing comparable.
>
> The paper reads this as a small, specific pathway carrying the prediction.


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

> **What the paper claims (Fig. 5).** The case study is not a one-off. Over 100 similar prompts, keeping only the top-20 pieces per layer recovers the model's own first choice 97–99% of the time on every GPT-2 size, and removing them makes it fail almost always. The paper calls these *fidelity* (keeping is enough) and *faithfulness* (removing breaks it).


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

> **What the paper claims (Fig. 6, App. F).** If the pieces are real functional units, the same few should show up whenever the model produces a positive adjective, whatever the exact prompt or adjective. The paper counts, for each layer, how often each piece is in a prompt's top-10. It finds that a handful of pieces per layer appear in most prompts, while the rest rarely do.


![E5 Base](figures_base/E5_freq.png)

The concentration the paper describes holds. Under $`D_\mathrm{target}`$, **SP1** (the largest singular direction) is in the per-sample top-10 for 47–90% of prompts in 21 of the 26 layers. In the late layers a few more join it, such as L34 SP2558 and L35 SP2/SP5/SP6.

<sub>**Settings:** as §3.1 · per-sample top-10 by SCA, counted over 100 samples per set</sub>

### 3.4 What the subspaces mean (paper Table 1; E1, E5, X3)

> **What the paper claims (Table 1, App. F.2, M).** The frequently recurring pieces have clear meanings, found by reading each piece's word list. On GPT2-Medium, the pieces that drive positive adjectives are labelled "positive qualities", "Respect and Worthiness", "vibrant leisure" and "Positive Excellence", most graded High. Each piece has two readings, one per sign, because SVD can flip a vector's sign.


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

> **What the paper claims (Fig. 4).** A single piece can be used as a control knob. Amplifying GPT2-Medium's layer-16 SP7 ("positive qualities") makes that layer's output favour *happy, strong, healthy*. Suppressing it turns the output into unrelated words (*file, resident, the, or*). Here α is the extra multiple of the piece added: α = 0 is unchanged, α > 0 amplifies, α < 0 suppresses.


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

> **What the paper claims (Table 8, App. H).** The method is not limited to adjectives. On 20 prompts covering grammar (*The dogs in the park → are*), facts (*The capital of Germany is → Berlin*), code and meaning, keeping the target's pathway restores the target and removing it destroys it. The target can even be a word the model would not have chosen itself: the method extracts a pathway *toward any chosen word*.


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

> **What the paper claims (Table 2, Fig. 8, App. G).** NaNA needs no training. Analysing every piece of one GPT-2 matrix takes under 2 minutes and under 1 GB of GPU memory, against about 30 minutes, 16 GB and 60 million training words for an SAE or transcoder. A full pathway for GPT2-XL takes 8.6 minutes, and time grows linearly with model size.


| | Qwen3-4B-Base (this port) | Paper (GPT-2) |
|---|---|---|
| SVD of one projection | 0.6 s | — |
| SVD + all 2,560 subspaces interpreted, one projection | **6.7 s, +0.42 GB** | < 2 min, < 1 GB |
| Pathway extraction over 26 layers + top-20 interpretation, one prompt | **17 s, +3.4 GB** (26 cached FP32 SVDs) | 8.59 min (GPT2-XL, top-20) |
| Resident model (BF16 + FP32 embedding copy) | 9.0 GB | — |

The efficiency claim holds at 4B parameters. The pathway timings are not directly comparable, because the official code reloads the model for every layer it interprets, while this port caches the model and the SVDs.

<sub>**Settings:** 1× A100 80GB PCIe, idle · peak memory measured above the resident model</sub>

### 3.8 Comparison with SAEs and transcoders (paper Fig. 7)

> **What the paper claims (Fig. 7).** At one layer of GPT-2 small (layer 10), rebuild the MLP's output from only its top-k components, using four kinds of components: SAE features, transcoder features, raw MLP neurons, and SCA-chosen pieces. SCA's pieces recover the model's prediction best. The SAE and transcoder curves flatten after about 60 components, and SCA keeps improving. The paper credits this to SCA requiring a piece to be both active and aimed at the target.


The test is the same as §4.2 (where it is described in full), run on Base at layers 30 and 35. The transcoders were trained on the post-trained Qwen3-4B, so their fit on Base is reported first. A TopK SAE was trained on Base for each layer.

| Proxy fit on Base | Layer 30 | Layer 35 |
|---|---|---|
| Transcoder FVU: Pile / $`D_\mathrm{gene}`$ | 0.36 / 0.62 | **0.65 / 8.8** (≈ 428 features active, against 15–44 elsewhere) |
| SAE FVU: Pile (in-sample) / $`D_\mathrm{gene}`$ | 0.21 / 0.48 | 0.04 / 0.47 (31% of latents dead) |
| Top-1 with the full transcoder / full SAE / zero MLP | 0.86 / 0.86 / 0.67 | 0.45 / 0.53 / 0.42 |

The post-trained transcoder transfers to Base at layer 30 (fit as on the post-trained model, 0.35), but not at layer 35: there it barely reconstructs anything, and replacing the layer with it is no better than zeroing the layer. So the layer-35 transcoder row shows a mismatched proxy, not a property of transcoders.

![X4 Base L30](figures_base/X4_sae_tc_L30.png)

![X4 Base L35](figures_base/X4_sae_tc_L35.png)

Top-1 accuracy on $`D_\mathrm{gene}`$:

| Layer · protocol · method | k = 1 | 10 | 30 | 50 | 100 | 200 | 1000 |
|---|---|---|---|---|---|---|---|
| L30 · A · MLP neurons | 0.72 | 0.70 | 0.70 | 0.74 | 0.81 | 0.86 | 0.92 |
| L30 · A · **DEU (NaNA)** | **0.73** | **0.73** | 0.73 | 0.72 | 0.69 | 0.64 | 0.61 |
| L30 · A · Transcoder | 0.70 | 0.67 | 0.78 | 0.81 | 0.85 | 0.87 | 0.86 |
| L30 · A · SAE | 0.69 | 0.68 | 0.76 | 0.79 | 0.83 | 0.88 | 0.86 |
| L30 · A · Random DEU | 0.67 | 0.65 | 0.68 | 0.68 | 0.67 | 0.68 | 0.81 |
| L30 · B · MLP neurons | 0.81 | 0.87 | 0.91 | 0.94 | 0.97 | 0.99 | 1.00 |
| L30 · B · DEU (NaNA) | 0.73 | 0.80 | 0.92 | 0.93 | 0.98 | 0.99 | 1.00 |
| L30 · B · Transcoder | 0.76 | 0.86 | 0.91 | 0.92 | 0.92 | 0.92 | 0.92 |
| L30 · B · SAE | 0.80 | 0.91 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 |
| L35 · A · MLP neurons | 0.44 | 0.56 | 0.60 | 0.49 | 0.68 | 0.63 | 0.83 |
| L35 · A · DEU (NaNA) | 0.32 | 0.44 | 0.46 | 0.48 | 0.51 | 0.39 | 0.27 |
| L35 · A · SAE | 0.38 | 0.38 | 0.38 | 0.53 | 0.55 | 0.54 | 0.53 |
| L35 · B · MLP neurons | 0.45 | 0.65 | 0.88 | 0.93 | 0.95 | 0.99 | 1.00 |
| L35 · B · **DEU (NaNA)** | 0.33 | 0.60 | **0.89** | **0.95** | **1.00** | 1.00 | 1.00 |
| L35 · B · SAE | 0.51 | 0.70 | 0.81 | 0.81 | 0.81 | 0.81 | 0.81 |

**Reading:**
- **With the paper's protocol (A), DEUs win only at small k, and only by a little.** At layer 30, DEUs are best for k ≤ 10 (0.73 against 0.67–0.72), the closest the paper's Fig. 7 comes to holding on Qwen. But the margin over zeroing the whole layer (0.67) is small, and past k = 50 the DEU curve *falls* while every other method rises to 0.86–0.92. At layer 35, DEUs are below raw neurons at every k.
- **With target-aware selection (B), DEUs catch up with raw neurons at k ≈ 30–100,** and then exceed the SAE and transcoder, which are capped by their reconstruction error (0.92–0.96 at layer 30, 0.73–0.81 at layer 35). At small k, the SAE and neurons need fewer components than DEUs.
- **Same pattern as on the post-trained model (§4.2).** Proxy saturation reproduces. "SCA's pieces are the best components" does not, except at layer 30 for k ≤ 10 under the paper's protocol.

<sub>**Settings:** Qwen3-4B-Base BF16 · layers 30 and 35, last token only · $`D_\mathrm{gene}`$ as §3.2 · SAEs: same recipe as §4.2, trained on Base (layer 30: 73 min, 0.1% dead latents; layer 35: 104 min, 31% dead) · transcoders: `mwhanna/qwen3-4b-transcoders` (trained on post-trained Qwen3-4B) · zeroing each layer's MLP output in turn: `results_base/X5_layer_zero_mlp.json` · 1× A100 80GB (GPU 1)</sub>

## 4. Contrast: post-trained Qwen3-4B

> **Why this section exists.** The paper only tests base models. Most models people use are post-trained for chat. Running everything again on post-trained Qwen3-4B shows whether that extra training changes the picture.


Every experiment of §3 was also run on `Qwen/Qwen3-4B`, with results in `results/` and figures in `figures/`.

### 4.1 Differences from Base

> **What to look for.** The paper's claims are about base models. If post-training changed the pieces themselves, their word lists would differ; if it only changed how the pieces combine, the lists would match but the numbers of pieces needed would not.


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

> **What the paper claims (Fig. 7).** Recap of §3.8: on one GPT-2 layer, SCA-chosen pieces recover the prediction better than the same number of SAE features, transcoder features or raw neurons, and the SAE and transcoder stop improving past about 60 components.
>
> **Words used here.** An *SAE* rewrites the MLP's output as a sparse mix of learned features. A *transcoder* learns to compute the MLP's output from its input through sparse features. *FVU* measures how much of the real output each one fails to reproduce.


**Layer 30**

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
- **The proxies' approximation error is real.** The paper's point about it holds. The full transcoder alone drops top-1 to 0.82, and the full SAE to 0.86, while neurons and DEUs reconstruct the layer exactly. That caps protocol A for both proxies. Under B, target-aware selection hides it: the SAE reaches 1.00 even though its full reconstruction gives 0.86, the same target bias as in §7.1.
- **One layer has a narrow range.** Zeroing the whole layer-30 MLP output still leaves 58% top-1, because the other layers compensate (`results/X5_layer_zero_mlp.json` has every layer). Mean target probability barely moves under protocol A (0.17–0.20 for every method), so top-1 accuracy is the informative metric. The raw target logit is not reliable here, because the final RMSNorm rescales every logit when the residual norm changes; the logit-recovery numbers in the JSON should be read with that in mind.


**Layer 35** (the last layer, and the most sensitive: zeroing its MLP output leaves 42% top-1):

![X4 L35](figures/X4_sae_tc_L35.png)

| k | 1 | 10 | 30 | 50 | 100 | 200 | 1000 |
|---|---|---|---|---|---|---|---|
| **A** · MLP neurons | 0.43 | 0.47 | 0.57 | 0.51 | 0.75 | 0.78 | 0.89 |
| **A** · DEU (NaNA, SCA frequency) | 0.38 | 0.46 | 0.50 | 0.52 | 0.60 | **0.65** | 0.42 |
| **A** · Transcoder | 0.40 | 0.48 | 0.48 | 0.48 | 0.48 | 0.48 | 0.48 |
| **A** · SAE | 0.51 | 0.47 | 0.47 | 0.70 | 0.72 | 0.72 | 0.72 |
| **A** · Random DEU | 0.43 | 0.43 | 0.44 | 0.47 | 0.44 | 0.51 | 0.62 |
| **B** · MLP neurons | 0.42 | 0.62 | 0.85 | 0.92 | 0.97 | 1.00 | 1.00 |
| **B** · DEU (NaNA) | 0.38 | 0.59 | 0.81 | **0.94** | **1.00** | 1.00 | 1.00 |
| **B** · Transcoder | 0.44 | 0.61 | 0.61 | 0.61 | 0.61 | 0.61 | 0.61 |
| **B** · SAE | 0.46 | 0.66 | 0.78 | 0.79 | 0.79 | 0.79 | 0.79 |

Reference points: unmodified model 1.00; layer-35 MLP output set to zero 0.42; full transcoder 0.48; full SAE 0.72.

- **The proxies saturate, as the paper reports.** The transcoder reconstructs this layer's output poorly on these prompts (FVU 0.80, against 0.13 on Pile text), and the full transcoder lifts top-1 only from 0.42 to 0.48. The SAE (FVU 0.34 on $`D_\mathrm{gene}`$) caps at 0.72–0.79. More components do not help either proxy past k ≈ 50.
- **DEUs beat both proxies once k ≥ 20 under protocol B,** and match raw neurons: 0.94 against 0.92 at k = 50, 1.00 against 0.97 at k = 100. This is the closest the paper's Fig. 7 comes to reproducing.
- **Under the paper's own protocol, DEUs are still not the best.** They beat the transcoder, but stay below raw neurons and the SAE from k = 50 on (best 0.65, against 0.89 and 0.72). Their curve also falls past k = 200, because the SCA-frequency ranking adds subspaces that help few prompts.

<sub>**Settings:** as layer 30 · SAE for layer 35: same recipe, 97 min, FVU 0.05 on Pile (in-sample), 9.7% of latents dead at the end · transcoder `layer_35.safetensors`</sub>

<sub>**Settings:** Qwen3-4B (BF16), layer 30, last token only, the other layers untouched · $`D_\mathrm{gene}`$ as §3.2 (100 prompts, target = model's own top-1) · transcoder: ReLU, no skip connection, input = MLP input after RMSNorm · SAE: TopK k = 64, 81,920 latents, Adam lr 8.9e-5, batch 4,096, AuxK on latents dead for 10M tokens (0.1% dead at the end), activations scaled to mean norm √d, position 0 skipped · FVU on Pile: 32 × 127 tokens from the start of the validation split (in-sample for the SAE) · random DEU: one fixed draw per k · 1× A100 80GB (GPU 0)</sub>

## 5. A third model: Llama-3-8B

> **Why this section exists.** The paper's claims are stated for Transformers in general but tested only on GPT-2. Llama-3-8B is a widely used base model, twice the size of Qwen3-4B, with 4,096 subspaces per layer. Unlike GPT-2 and Qwen3, it also uses separate input and output embeddings.

**Port change for separate (untied) embeddings.** SCA's target vector $`t^*`$ must be the *output* (unembedding) row, so that $`c_i`$ stays exactly the piece's direct push on the target's score. Effectors are read through the output embedding, and detectors through the input embedding. For tied models the two are the same matrix, so nothing changes there. The sanity check holds: $`\sum_i c_i`$ = direct contribution (layer 31: 2.829 against 2.828), and keeping all subspaces reproduces the model to within 0.13 logits.

![E4 Llama](figures_llama3_8b/E4_gene.png)

| | GPT2-Medium | Qwen3-4B-Base | **Llama-3-8B** |
|---|---|---|---|
| Subspaces per layer | 1,024 | 2,560 | 4,096 |
| $`D_\mathrm{gene}`$ top-1, keep top-20 / 100 / 500 / 1000 | 1.00 / 1.00 / — / — | 0.28 / 1.00 / — / — | **0.00 / 0.01 / 0.82 / 1.00** |
| $`D_\mathrm{gene}`$ top-1, remove top-10 (random 10) | 0.04 (0.82) | 0.00 (0.89) | **0.01 (0.98)** |
| Case study: k at which " happy" is restored | 5 | 30 | **500** (p = 0.97) |
| Anchor targets at rank 1 with the top-50 kept | 20 / 20 | 19 / 20 | **1 / 20** |
| Best positive-adjective effector (mean z) | — | 1.62 | 2.08, but its tokens are *and, the, a, in* |
| Top-1 when one layer's MLP output is zeroed | — | 0.42–0.95 | 0.47–0.94; **0.13 at the last layer** |

- **Necessity is the cleanest of any model.** Removing the top-10 subspaces per layer leaves 1% top-1, removing 10 random ones leaves 98%.
- **Sufficiency fails until k is very large.** With up to 100 subspaces kept per layer the output is junk (*…, …\n, ://*). Recovery starts at k = 200 (20%) and is complete at k = 1,000, a quarter of each matrix.
- **At that point the result is pure target bias.** With 1,000 kept, P(target) is 1.00 and the top predictions are all variants of the target: *happy, Happy, happiness, happier, unhappy*. The kept subspaces were chosen for pushing " happy", and nothing else survives.
- **The trend across models** is that the number of subspaces needed to recover a prediction grows much faster than the matrix: about 1–2% of each layer's subspaces for GPT-2, 2% for Qwen3-4B-Base, 4% for the post-trained Qwen3-4B, and 12–25% for Llama-3-8B.

<sub>**Settings:** `meta-llama/Meta-Llama-3-8B` (base), BF16 · layers 9–31 (from 28% depth, as in the paper) · the tokenizer adds `<|begin_of_text|>` · k grid extended to 2,000 for §3.1/§3.2-style runs · results `results_llama3_8b/`, figures `figures_llama3_8b/` · 1× A100 80GB (GPU 1)</sub>

## 6. The remaining paper experiments (GPT-2)

These reproduce the paper's last figures and appendix items in their original setting, on GPT-2 small and GPT2-Medium. Figures are in `figures_paper/`.

### 6.1 Paper Fig. 7 in its original setting: GPT-2 small, layer 10, the paper's own SAE and transcoder

> **What the paper claims (Fig. 7).** At GPT-2 small's layer 10, keeping the top-k SCA subspaces recovers the model's prediction better than keeping the top-k SAE features, transcoder features or MLP neurons (chosen by activation variance). SCA gives the lowest average target rank and the highest average target probability. The SAE and transcoder stop improving past about 60 components, while SCA keeps improving. Random subspaces do much worse.

The baselines are exactly the paper's: [`tommmcgrath/gpt2-small-mlp-out-saes`](https://huggingface.co/tommmcgrath/gpt2-small-mlp-out-saes) (layer 10, 24,576 features) and [`pchlenski/gpt2-transcoders`](https://huggingface.co/pchlenski/gpt2-transcoders) (layer 10, 24,576 features), loaded with the official repository's `sae_training` code.

![X4 GPT-2 small](figures_gpt2_small/X4_sae_tc_L10.png)

| Proxy fit | Transcoder | SAE |
|---|---|---|
| FVU on Pile / on $`D_\mathrm{gene}`$ last tokens | 0.28 / 0.72 | 0.38 / 1.14 |
| Top-1 when the layer is replaced by the full proxy | 0.81 | 0.73 |

Reference points: unmodified 1.00; layer-10 MLP output zeroed 0.69.

| Protocol · method | k = 1 | 5 | 10 | 20 | 50 | 100 | 500 |
|---|---|---|---|---|---|---|---|
| A · DEU (NaNA): top-1 / mean rank | 0.69 / 1.8 | **0.74** / 1.8 | 0.71 / 1.8 | 0.71 / 1.7 | 0.62 / 1.9 | 0.57 / 1.8 | 0.64 / 1.6 |
| A · Transcoder | 0.70 / 1.6 | **0.78 / 1.5** | **0.78 / 1.5** | 0.76 / 1.4 | 0.78 / 1.3 | 0.79 / 1.3 | **0.81 / 1.2** |
| A · SAE | 0.70 / 1.6 | 0.70 / 1.6 | 0.72 / 1.5 | 0.75 / 1.4 | 0.74 / 1.4 | 0.74 / 1.4 | 0.73 / 1.4 |
| A · MLP neurons | 0.71 / 1.7 | 0.63 / 2.0 | 0.59 / 2.2 | 0.60 / 2.1 | 0.63 / 2.1 | 0.72 / 1.9 | 0.78 / 1.4 |
| A · Random DEU | 0.71 / 1.7 | 0.73 / 1.7 | 0.73 / 1.6 | 0.71 / 1.7 | 0.73 / 1.6 | 0.72 / 1.6 | 0.79 / 1.4 |
| B · DEU (NaNA): top-1 | 0.73 | **0.85** | **0.90** | **0.96** | **1.00** | 1.00 | 1.00 |
| B · MLP neurons | 0.67 | 0.76 | 0.84 | 0.93 | 0.99 | 1.00 | 1.00 |
| B · Transcoder | 0.74 | 0.83 | 0.86 | 0.88 | 0.89 | 0.89 | 0.89 |
| B · SAE | 0.76 | 0.78 | 0.78 | 0.78 | 0.78 | 0.79 | 0.79 |

**Reading:**
- **Proxy saturation reproduces exactly.** The transcoder levels off at 0.78–0.81 top-1 and the SAE at 0.73–0.75, at or below their full reconstructions. This is the paper's "saturation beyond k > 60".
- **With the paper's selection rule, SCA is *not* best on rank or top-1.** The transcoder has the lowest (or tied-lowest) mean rank at every k ≥ 2. SCA's top-1 peaks at k = 5 (0.74) and then *falls* below the zero-MLP baseline (0.55–0.64 for k = 50–500). The frequency ranking adds subspaces that help few prompts and hurt the rest.
- **SCA does have the highest mean probability at large k** (0.079 at k = 100 and 0.100 at k = 500, against 0.074–0.075 for the transcoder and 0.082 for the unmodified model). That matches the paper's Fig. 7b, but it overshoots the real model, which is the target bias of §7.1.
- **With target-aware selection (B), DEUs are the best basis on GPT-2 small.** They reach 0.90 at k = 10 and 1.00 at k = 30, ahead of neurons (0.84, 0.96), the transcoder (capped at 0.89) and the SAE (capped at 0.79). This is the strongest support for "SVD subspaces are a better basis" found anywhere in this reproduction. It holds on GPT-2 small, but not on Qwen3 (§3.8, §4.2), where neurons match or beat DEUs.

<sub>**Settings:** GPT-2 small FP32, layer 10, last token · $`D_\mathrm{gene}`$ (100 prompts, target = model's top-1) · baselines run on TransformerLens-equivalent activations: transcoder input = LayerNorm-normalised residual before ln_2's affine; targets = MLP output minus its mean (a constant added to the residual is removed by every later LayerNorm, so injecting it is exact) · SAE input scale √d / mean norm = 0.362, estimated on Pile text (a grid search confirms it minimises the SAE's error) · neurons and DEUs include c_proj's bias · [compare_gpt2_paper.py](compare_gpt2_paper.py)</sub>

### 6.2 Paper Fig. 3 and Fig. 4 as figures

> **What the paper shows (Fig. 3, 4).** Grids of the model's top-15 predictions. Fig. 3: as more top subspaces are kept, the list fills with positive adjectives; as more are removed, it turns into generic words. Fig. 4: as one "positive qualities" subspace is scaled up, the layer's output favours *happy, strong, healthy*; scaled down, *file, resident, the, or*.

GPT2-Medium (dark: target; light: positive adjectives from $`D_\mathrm{target}`$):

![Fig. 3 GPT2-Medium](figures_paper/fig3_results_gpt2_medium.png)

![Fig. 4 GPT2-Medium](figures_paper/fig4_results_gpt2_medium.png)

Both match the paper. The same grids for the other models are in `figures_paper/fig3_*.png` and `fig4_*.png`. On Qwen3-4B-Base and Llama-3-8B, small k fills the grid with punctuation and fragments instead of adjectives (§3.1, §5).

### 6.3 App. I.4: two weak subspaces, L16 SP5 and SP9

> **What the paper claims (App. I.4).** Subspaces that contribute little to " happy" still carry their own meaning, and scaling them shifts the output toward it. GPT2-Medium L16 SP5 reads as "insufficiency concepts" / "inspection actions" and SP9 as "criticism and feedback" / "historical decades". Their contributions are only 0.073 and 0.0623, so larger scaling factors are needed than for SP7.

| | Paper | This port |
|---|---|---|
| SP5 contribution / rank in layer | 0.073 | **0.0732** / 141st |
| SP5 directions | insufficiency / inspection | *fewer, lack, weak, lacking, deficient* / *inspecting, inspect, Discuss, organizing* |
| SP9 contribution / rank in layer | 0.0623 | **0.0625** / 161st |
| SP9 directions | criticism and feedback / historical decades | *notices, comments, complaints, accusations, criticism* / *1900, 1970, circa, 1880, XIV* |

The contributions and readings match the paper to three digits. Scaling reproduces only weakly. At α = −32, SP5 brings *low, weak, only* into the layer's top tokens. SP9 never surfaces criticism or year tokens, even at ±32 (`figures_paper/figI4_*.png`).

### 6.4 App. I.3: "The capital of Germany is"

> **What the paper claims (App. I.3).** GPT2-Medium predicts " Frankfurt" instead of the correct " Berlin". SCA can trace the pathway of this wrong answer: keeping it restores " Frankfurt", and removing it demotes " Frankfurt".

![I.3](figures_paper/figI3_germany.png)

- **The model's answer differs from the paper's.** Here GPT2-Medium (the official Hugging Face checkpoint) predicts **" Berlin"** (p = 0.13); " Frankfurt" is 12th. The paper's setup must differ in some detail not given in the text.
- **The pathway analysis still works for both targets.** For " Frankfurt", keeping the top-10 subspaces makes it rank 1, and removing them sends it to rank 61 while " Berlin" stays first. For " Berlin", keeping 10 restores it and removing 50 sends it to rank 94. The kept-subspace outputs are city words (*city, capital, Frankfurt, Berlin, Cologne, Munich*), a coherent "German city" pathway.

### 6.5 App. L: which layer the intervention starts at

> **What the paper claims (App. L).** On GPT2-Medium, starting the intervened range at layer 5, 6, 7 or 8 (always ending at 23) gives nearly the same recovery curves. The choice of starting layer does not matter.

![App. L](figures_paper/figL_start_layer.png)

**Reproduced.** Top-1 with the top-5 kept is 0.79 / 0.83 / 0.82 / 0.80 for starts 5–8, and 0.99 for all four at k = 10.

### 6.6 App. I.2: which subspaces make the top-20

> **What the paper claims (App. I.2).** The most important subspaces sit at low indices, the directions with the largest singular values. Higher-index subspaces add smaller, complementary contributions.

![I.2](figures_paper/figI2_top20_indices.png)

**Partly reproduced on GPT-2, not on Qwen3 or Llama.** On GPT2-Medium, the largest contributions (big dots) are often among the first 20 subspaces (layers 9–16, 23), but most of each top-20 lies between index 20 and 1,000. On Qwen3-4B-Base and Llama-3-8B, nearly all of the top-20 have indices in the hundreds or thousands; only the last layers use the top few (e.g. Base's SP1 at layers 23–35). Prediction-relevant directions are not the high-variance ones.

### 6.7 App. G.1 / Fig. 8 and G.2: cost across models and across k

> **What the paper claims (App. G).** G.1: interpreting every subspace of a layer takes time and memory that grow linearly with the matrix size, about 7 min and 6.5 GB per layer for GPT2-XL. G.2: pathway extraction takes about the same time whether 1 or 100 subspaces are kept.

![G](figures_paper/figG_cost.png)

| Model | d × n | All subspaces of $`W_\mathrm{down}`$ + $`W_\mathrm{up}`$ interpreted | Peak extra memory | Pathway, k = 1 → 100 (cold SVD) |
|---|---|---|---|---|
| GPT-2 small | 2.4M | 2.5 s | 0.05 GB | 0.7 → 1.6 s |
| GPT2-Medium | 4.2M | 16.3 s | 0.08 GB | 1.6 → 4.2 s |
| Qwen3-4B-Base | 24.9M | 13.1 s | 0.43 GB | 16.0 → 21.6 s |
| Llama-3-8B | 58.7M | 25.4 s | 1.01 GB | 46.7 → 52.7 s |

- **Memory grows with matrix size,** roughly linearly, and stays small: 1 GB for a Llama-3-8B layer, against the paper's 6.5 GB for GPT2-XL.
- **Runtime does not follow matrix size here,** because this port's runtime is dominated by decoding token strings for the word lists, not by the SVD. GPT2-Medium is slower than Qwen3-4B-Base because GPT-2 runs in FP32. Every model takes well under the paper's 7 minutes.
- **G.2 reproduces.** When the SVDs are computed on the fly, as in the official code, extraction time is nearly flat in k for the large models: +35% for Qwen and +13% for Llama from k = 1 to 100. With the SVDs cached, only the interpretation part grows, linearly with k.

<sub>**Settings:** one prompt ("The cat looks very" → " happy"), all intervened layers · "cold" recomputes every layer's SVD, "warm" reuses it · [paper_extras.py](paper_extras.py), [make_paper_figs.py](make_paper_figs.py) · 1× A100 80GB (GPU 1)</sub>

## 7. Discussion

### 7.1 Why reconstruction needs more subspaces, and a caveat on the metric

> **The paper's position.** Keeping the top-20 pieces per layer recovers the prediction, so the pathway is sufficient on its own (§3.2). This section explains why Qwen needs more pieces, and why the test itself overstates sufficiency for any model.


- **More directions to share the work.** With 2,560 directions per layer, each prediction is spread over more DEUs than in GPT-2.
- **Reconstruction removes almost all of the MLP output.** Gene keeps only k directions in each of 26 layers. In Qwen3, most of what the MLPs write lies in generic directions; SP1 alone appears for most prompts. Removing them corrupts the residual stream (the output becomes *I, A, s, \n*) before the target-specific directions can matter.
- **Gene is biased toward the target.** The kept subspaces are chosen *because* they push the target up. At k = 100, mean P(target) on Base is 0.72, against about 0.12 for the unmodified model. On the post-trained model, P(" happy") reaches 0.98 although the model's own answer is " tired". So "recovery" partly measures selection bias, not only sufficiency. The paper's top-1 numbers are subject to the same bias.
- **Ablation is the cleaner test,** and it reproduces on both checkpoints.

### 7.2 Why the subspaces read less clearly than in GPT-2

> **The paper's position.** The pieces that drive a prediction are semantically meaningful (§3.4), and the SVD basis is special because each piece is a separate input-to-output channel (paper App. D). This section discusses why that does not show on Qwen.


- **Generic directions dominate the top contributions.** The largest singular directions (SP1 in most layers, SP2/SP5 at layer 35) top the contribution list for nearly every prompt. Their token lists are the same in every layer, which suggests they hold features shared by all inputs rather than semantics. On Base, L35 SP2 turns out to control answer *format* (§3.5), which its token list does not reveal.
- **Vocabulary, not post-training.** Qwen3's 152k-token vocabulary is multilingual and heavy on code, which makes raw token lists noisier than GPT-2's 50k English BPE. Post-training is not the cause: both checkpoints give nearly the same lists.
- **Semantic directions do exist,** but for other concepts: noun categories (L26 SP7) and numbers (L31 SP5, SP7).

## 8. Deviations and limitations

> **The paper's own caveats (App. B, C).** SAE and transcoder features are not the same kind of object as SVD pieces, so the paper limits every method to the same number of components to compare them fairly. Its semantic labels depend on the LLM that produced them. It studies only MLP layers and only next-word prediction.


- **Two checkpoints.** Base is the main model because it matches the paper's setting; the post-trained model is reported as a contrast (§4).
- **SAE / transcoder comparison.** It covers layers 30 and 35 on both checkpoints. The transcoder is a public one trained on the post-trained model; on Base it fits layer 30 but not layer 35 (§3.8). The SAEs were trained here with a single configuration and no tuning. The paper's App. J also compares JumpReLU and BatchTopK SAEs; only TopK is used here.
- **$`D_\mathrm{gene}`$ is rebuilt** from the $`D_\mathrm{prefix}`$ prefixes, because the paper's file is not in the repository. On Base, a quarter of the targets are the blank ` ______`.
- **Random baseline.** Here it samples uniformly from all 2,560 subspaces, as the paper's text describes. The official script's `--use_random_index` samples only from the saved top-50 SCA list.
- **Readability is judged by eye** from token lists. The paper used an LLM to label directions and assign High/Med/Low levels (App. K, M).
- **Not yet run:** the paper's App. J tasks (gender pronouns, subject–verb agreement), GPT2-Large and GPT2-XL, and the LLM-graded interpretability counts (App. K, M).
- **One run, greedy.** Random baselines use 5 seeds in §3.1 and one seed per prompt in §3.2.

## 9. Reproduce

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

# Llama-3-8B (untied embeddings handled automatically); wider k grid for reconstruction
#   NANA_MODEL=/path/to/Meta-Llama-3-8B NANA_RESULTS=results_llama3_8b NANA_FIGURES=figures_llama3_8b NANA_LABEL=Llama-3-8B
#   NANA_KS=1,2,5,10,20,50,100,200,500,1000,2000 $PY run_experiments.py case gene

# Paper Fig. 7 on GPT-2 small with the paper's SAE / transcoder (in ../assets/gpt2_paper_baselines/), and App. G.2, I.3, I.4, L
#   NANA_MODEL=/path/to/gpt2-small NANA_RESULTS=results_gpt2_small $PY compare_gpt2_paper.py
#   NANA_MODEL=/path/to/gpt2-medium NANA_RESULTS=results_gpt2_medium $PY paper_extras.py i4 i3 lstart g2
#   $PY make_paper_figs.py

# GPT-2 validation: same scripts, local checkpoints of openai-community/gpt2 and gpt2-medium
#   NANA_MODEL=/path/to/gpt2-medium NANA_RESULTS=results_gpt2_medium NANA_FIGURES=figures_gpt2_medium NANA_LABEL=GPT2-medium
#   $PY run_experiments.py case scale anchors interp freq gene cost --scale_layer 16 --scale_sub 7

# Qwen3-4B (post-trained): the same scripts with the defaults (results/, figures/, assets_sae/)
unset NANA_MODEL NANA_RESULTS NANA_FIGURES NANA_LABEL; export CUDA_VISIBLE_DEVICES=0
$PY run_experiments.py case scale anchors interp freq gene cost && $PY run_extra.py && $PY make_plots.py
```

The post-trained model is read offline from the shared Hugging Face cache (`HF_HOME=/workspace/models`); the Base checkpoint is a local download.
