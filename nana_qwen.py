"""NaNA (Native Network Anatomy, Xue & Andrzejak, ICML 2026) for Qwen3 / Llama-style gated MLPs.

Port of the official GPT-2 code (github.com/minxue29031/NaNA), same algorithm:
  * DEUs: W_down (d x n, nn.Linear layout) = sum_i s_i u_i v_i^T. Effector u_i lives in the residual
    space (d), detector v_i in the MLP hidden space (n).
  * SCA (paper Eq. 9-11; official circuit_analysis.py, mode DeEf): for the last-token input z of
    down_proj and target embedding t*, c_i = (s_i v_i^T z) (t* u_i). Top-k = largest signed c.
  * Interventions (paper Eq. 16-18; official hook_io.py): a forward hook on down_proj replaces the
    LAST token's output with z @ W_new^T, W_new = rebuild (top-k only), ablation (W - top-k) or
    scaling (W + a s_i u_i v_i^T). No bias (Qwen3 has none; the official runs used none either).
  * Interpretation: effector score S_i = W_emb u_i (Eq. 3); detector of W_up / W_gate with the
    RMSNorm weight folded in, S'_i = W_emb v_i (Eq. 4); both signs (SVD sign ambiguity).

Supports GPT-2 (Conv1D, GELU MLP, LayerNorm; run in FP32 as the official code) and Qwen3/Llama-style
models (gated MLP, RMSNorm; BF16). Interventions add no bias, as the official hooks (GPT-2's c_proj bias
is therefore dropped from the last-token output, exactly as in the official runs).

Differences forced by the architecture (documented in README.md):
  * Qwen3's MLP is gated: z = silu(W_gate x) * (W_up x). SCA only needs z, so it is unchanged.
    Up- AND gate-projection detectors are both interpreted.
  * Qwen3-4B ties input and output embeddings (like GPT-2), so t* = W_emb[target] is the
    unembedding row, as SCA assumes. The final RMSNorm is ignored, as in the paper/code.
"""
import os
import random

os.environ['HF_HUB_OFFLINE'] = '1'  # must be set before transformers / huggingface_hub are imported
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL_ID = os.environ.get('NANA_MODEL', 'Qwen/Qwen3-4B')  # path or Hub id


class NaNA:
    def __init__(self, model_id=MODEL_ID, device='cuda', dtype=None):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        probe = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32) if dtype is None else None
        self.arch = 'gpt2' if getattr(probe, 'transformer', None) is not None else 'llama'
        if dtype is None:   # GPT-2 in FP32 like the official code; Qwen/Llama in BF16
            dtype = torch.float32 if self.arch == 'gpt2' else torch.bfloat16
        self.model = (probe if dtype == torch.float32 and probe is not None
                      else AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)).to(device).eval()
        del probe
        cfg = self.model.config
        self.tied = bool(cfg.tie_word_embeddings)
        self.layers = self.model.transformer.h if self.arch == 'gpt2' else self.model.model.layers
        self.kinds = ('down', 'up') if self.arch == 'gpt2' else ('down', 'up', 'gate')
        self.n_layers = len(self.layers)
        self.W_E = self.model.get_input_embeddings().weight.detach().float()  # [V, d] input side (detectors)
        # Output side (effectors, SCA's t*): the unembedding. Same tensor when embeddings are tied (GPT-2, Qwen3);
        # Llama-3 unties them, and SCA's c_i is the direct target-logit contribution only with the unembedding row.
        self.W_U = self.W_E if self.tied else self.model.get_output_embeddings().weight.detach().float()
        self._svd = {}

    # ---------------------------------------------------------------- weights / SVD
    def mlp(self, layer):
        return self.layers[layer].mlp

    def down(self, layer):
        """The down-projection module (its forward input is z, the post-activation MLP state)."""
        return self.mlp(layer).c_proj if self.arch == 'gpt2' else self.mlp(layer).down_proj

    def W_down(self, layer):
        """[d, n] in nn.Linear layout. GPT-2's Conv1D stores [n, d]."""
        w = self.down(layer).weight.float()
        return w.T if self.arch == 'gpt2' else w

    def W_in(self, layer, kind):
        """Up / gate projection [n, d] with the pre-MLP norm weight folded into its columns."""
        if self.arch == 'gpt2':
            assert kind == 'up'
            return self.mlp(layer).c_fc.weight.float().T * self.layers[layer].ln_2.weight.float()
        return getattr(self.mlp(layer), f'{kind}_proj').weight.float() * self.layers[layer].post_attention_layernorm.weight.float()

    @torch.no_grad()
    def svd(self, layer, kind='down'):
        """kind='down': W_down [d, n]. kind='up'/'gate': W [n, d] * RMSNorm weight (folded, as c_fc*ln_2 in the
        official code). Returns U [a, r], S [r], Vh [r, b] in fp32 on the device."""
        key = (layer, kind)
        if key not in self._svd:
            W = self.W_down(layer) if kind == 'down' else self.W_in(layer, kind)
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            self._svd[key] = (U, S, Vh)
        return self._svd[key]

    def token_id(self, word):
        return self.tok.encode(word, add_special_tokens=False)[0]

    def encode(self, text):
        return self.tok(text, return_tensors='pt').to(self.device)

    # ---------------------------------------------------------------- clean pass
    @torch.no_grad()
    def capture(self, text, layers):
        """Last-token input z of down_proj for each layer (clean run) and the final logits."""
        z, handles = {}, []
        for l in layers:
            def hook(_m, inp, _out, l=l):
                z[l] = inp[0][0, -1].detach().float()
            handles.append(self.down(l).register_forward_hook(hook))
        try:
            logits = self.model(**self.encode(text)).logits[0, -1].float()
        finally:
            for h in handles:
                h.remove()
        return z, logits

    # ---------------------------------------------------------------- SCA
    @torch.no_grad()
    def sca(self, z, layer, target_id):
        """Return detector d, effector e, contribution c (each [r])."""
        U, S, Vh = self.svd(layer)
        d = S * (Vh @ z)
        e = self.W_U[target_id] @ U
        return d, e, d * e

    def top_subspaces(self, c, k):
        return torch.topk(c, k).indices

    # ---------------------------------------------------------------- interventions
    def _hook_last(self, fn):
        def hook(_m, inp, out):
            z = inp[0][:, -1].float()                    # [B, n]
            out = out.clone()
            out[:, -1] = fn(z).to(out.dtype)
            return out
        return hook

    @torch.no_grad()
    def run_with(self, text, layer_fns):
        """layer_fns: {layer: f(z [B, n]) -> y [B, d]} replacing the last-token down_proj output."""
        handles = [self.down(l).register_forward_hook(self._hook_last(f)) for l, f in layer_fns.items()]
        try:
            return self.model(**self.encode(text)).logits[0, -1].float()
        finally:
            for h in handles:
                h.remove()

    def rebuild_fn(self, layer, idx, mode):
        """mode 'gene': y = sum_{i in idx} s_i u_i v_i^T z ; 'abla': y = W z - that."""
        U, S, Vh = self.svd(layer)
        Ui, Si, Vi = U[:, idx], S[idx], Vh[idx]
        W = self.W_down(layer)
        if mode == 'gene':
            return lambda z: ((z @ Vi.T) * Si) @ Ui.T
        if mode == 'abla':
            return lambda z: z @ W.T - ((z @ Vi.T) * Si) @ Ui.T
        raise ValueError(mode)

    def scale_fn(self, layer, i, alpha):
        U, S, Vh = self.svd(layer)
        W = self.W_down(layer)
        u, s, v = U[:, i], S[i], Vh[i]
        return lambda z: z @ W.T + alpha * s * (z @ v)[:, None] * u[None, :]

    # ---------------------------------------------------------------- vocabulary projections
    def top_tokens(self, scores, k=20, ascii_only=False):
        scores = scores.clone()
        if ascii_only:
            scores[~self.ascii_mask()] = -float('inf')
        vals, idx = torch.topk(scores, k)
        return [(self.tok.decode([int(i)]), float(v)) for i, v in zip(idx, vals)]

    def ascii_mask(self):
        if not hasattr(self, '_ascii'):
            V = self.W_E.shape[0]
            m = torch.zeros(V, dtype=torch.bool)
            for i in range(min(V, len(self.tok))):
                s = self.tok.decode([i]).strip()
                m[i] = bool(s) and s.isascii() and any(ch.isalnum() for ch in s)
            self._ascii = m.to(self.device)
        return self._ascii

    @torch.no_grad()
    def interpret(self, layer, kind, indices, k=20, ascii_only=True):
        """Effector of W_down (u_i) or detector of W_up/W_gate (v_i), both polarities."""
        U, S, Vh = self.svd(layer, kind)
        out = []
        for i in indices:
            vec = U[:, i] if kind == 'down' else Vh[i]
            sc = (self.W_U if kind == 'down' else self.W_E) @ vec
            out.append({'subspace': int(i) + 1, 'sigma': float(S[i]),
                        'positive': self.top_tokens(sc, k, ascii_only),
                        'negative': [(t, -v) for t, v in self.top_tokens(-sc, k, ascii_only)]})
        return out

    # ---------------------------------------------------------------- metrics
    @staticmethod
    def target_stats(logits, target_id):
        p = torch.softmax(logits, -1)
        rank = int((logits > logits[target_id]).sum()) + 1
        return {'rank': rank, 'prob': float(p[target_id]), 'logit': float(logits[target_id]),
                'top1': int(logits.argmax()) == target_id}


def seeded_random_idx(n_total, k, seed):
    rng = random.Random(seed)
    return torch.tensor(sorted(rng.sample(range(n_total), k)))


START = {12: 4, 24: 7, 36: 10, 48: 12}  # paper, App. I.1: GPT-2 4-11, Medium 7-23, Large 10-35, XL 12-47


def default_layers(n_layers):
    """Middle-to-late range used by the paper for each GPT-2 size; Qwen3-4B (36 layers) uses GPT2-Large's."""
    return list(range(START.get(n_layers, round(0.28 * n_layers)), n_layers))


def setup_env():
    """Kept for the scripts' call sites; the environment is set at import time above."""
