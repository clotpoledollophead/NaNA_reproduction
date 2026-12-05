"""Train a TopK SAE (Gao et al., 2024) on Qwen3-4B's layer-L MLP output, the analogue of the GPT-2
MLP-output SAEs the paper compares against (tommmcgrath/gpt2-small-mlp-out-saes, 768 x 24,576).

Activations are generated on the fly from the Pile (uncopyrighted) validation split, in chunks that
are shuffled on the GPU and trained on once. Position 0 of each sequence is skipped (attention-sink
token with outlier norms). Activations are divided by a fixed scale so the mean norm is sqrt(d).

  CUDA_VISIBLE_DEVICES=0 python train_sae.py --layer 30 --tokens 50_000_000
"""
import argparse
import io
import json
import math
import os
import time
from pathlib import Path

import torch
import zstandard

from nana_qwen import NaNA

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / 'assets'


class TopKSAE(torch.nn.Module):
    def __init__(self, d, n, k):
        super().__init__()
        self.k = k
        W = torch.randn(n, d)
        W /= W.norm(dim=1, keepdim=True)
        self.W_dec = torch.nn.Parameter(W.clone())            # [n, d], unit rows
        self.W_enc = torch.nn.Parameter(W.T.clone())          # [d, n]
        self.b_enc = torch.nn.Parameter(torch.zeros(n))
        self.b_dec = torch.nn.Parameter(torch.zeros(d))

    def pre(self, x):
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def encode(self, x, k=None):
        pre = self.pre(x)
        val, idx = torch.topk(pre, k or self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, torch.relu(val)), pre

    def decode(self, f):
        return f @ self.W_dec + self.b_dec

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec /= self.W_dec.norm(dim=1, keepdim=True)


def pile_texts(path):
    with open(path, 'rb') as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding='utf-8')
        for line in reader:
            yield json.loads(line)['text']


def token_stream(tok, path, seq_len):
    buf = []
    for text in pile_texts(path):
        buf.extend(tok.encode(text) + [tok.eos_token_id])
        while len(buf) >= seq_len:
            yield buf[:seq_len]
            buf = buf[seq_len:]


class Stop(Exception):
    pass


@torch.no_grad()
def activations(nn, seqs, layer):
    """Layer-`layer` MLP output for a batch of token sequences (forward stops after that MLP)."""
    out = {}

    def hook(_m, _i, o):
        out['y'] = o
        raise Stop
    h = nn.mlp(layer).register_forward_hook(hook)
    try:
        nn.model(input_ids=torch.tensor(seqs, device=nn.device))
    except Stop:
        pass
    finally:
        h.remove()
    return out['y'][:, 1:].reshape(-1, out['y'].shape[-1])  # drop position 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', type=int, default=30)
    ap.add_argument('--tokens', type=int, default=50_000_000)
    ap.add_argument('--expansion', type=int, default=32)
    ap.add_argument('--k', type=int, default=64)
    ap.add_argument('--seq_len', type=int, default=256)
    ap.add_argument('--fwd_batch', type=int, default=64)
    ap.add_argument('--chunk_tokens', type=int, default=2_000_000)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--k_aux', type=int, default=512)
    ap.add_argument('--dead_tokens', type=int, default=10_000_000)
    args = ap.parse_args()
    torch.manual_seed(0)
    nn = NaNA()
    d = nn.W_E.shape[1]
    n = d * args.expansion
    sae = TopKSAE(d, n, args.k).cuda()
    lr = 2e-4 / math.sqrt(n / 2**14)                          # Gao et al. scaling
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999), eps=6.25e-10)
    stream = token_stream(nn.tok, ASSETS / 'val.jsonl.zst', args.seq_len)
    last_fired = torch.zeros(n, dtype=torch.long, device='cuda')
    seen, step, scale, t0, log = 0, 0, None, time.time(), []
    out_dir = ROOT / os.environ.get('NANA_SAE_DIR', 'assets_sae')
    out_dir.mkdir(exist_ok=True)
    while seen < args.tokens:
        chunk = []
        while sum(c.shape[0] for c in chunk) < args.chunk_tokens:
            seqs = [next(stream) for _ in range(args.fwd_batch)]
            chunk.append(activations(nn, seqs, args.layer))
        X = torch.cat(chunk)
        del chunk
        if scale is None:
            scale = float(X.float().norm(dim=1).mean() / math.sqrt(d))
            with torch.no_grad():
                sae.b_dec.copy_((X[:65536].float() / scale).mean(0))
        X = X[torch.randperm(X.shape[0], device=X.device)]
        for i in range(0, X.shape[0] - args.batch + 1, args.batch):
            x = X[i:i + args.batch].float() / scale
            with torch.autocast('cuda', dtype=torch.bfloat16):
                f, pre = sae.encode(x)
                xh = sae.decode(f)
            err = (xh.float() - x)
            mse = err.pow(2).sum(-1).mean()
            fired = (f > 0).any(0)
            last_fired[fired] = seen
            dead = (seen - last_fired) > args.dead_tokens
            aux = torch.zeros((), device='cuda')
            if dead.any() and step > 0:              # AuxK: dead latents reconstruct the residual error
                pre_dead = pre.float().masked_fill(~dead, -float('inf'))
                kk = min(args.k_aux, int(dead.sum()))
                v, ix = torch.topk(pre_dead, kk, dim=-1)
                f_aux = torch.zeros_like(pre_dead).scatter_(-1, ix, torch.relu(v))
                aux = (f_aux @ sae.W_dec - err.detach()).pow(2).sum(-1).mean() / 32
            loss = mse + aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sae.normalize_decoder()
            seen += args.batch
            step += 1
            if step % 200 == 0:
                fvu = float(err.pow(2).sum() / (x - x.mean(0)).pow(2).sum())
                rec = {'step': step, 'tokens': seen, 'fvu': fvu, 'mse': float(mse), 'aux': float(aux),
                       'dead_frac': float(dead.float().mean()), 'min': (time.time() - t0) / 60}
                log.append(rec)
                print(json.dumps(rec), flush=True)
        del X
    torch.save({'state_dict': sae.state_dict(), 'scale': scale, 'layer': args.layer, 'k': args.k, 'd': d, 'n': n,
                'tokens': seen, 'lr': lr, 'log': log}, out_dir / f'topk_sae_L{args.layer}.pt')
    print('saved', out_dir / f'topk_sae_L{args.layer}.pt', f'{(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
