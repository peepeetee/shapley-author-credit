"""The study's model: nanoGPT's CPU-demo size (4 layers, 4 heads, 128 dimensions, 64-character context),
as one TinyGPT or as n independent copies trained together in one BatchedTinyGPT. Copied from bench_gpu.py,
with the vocabulary set to the 96-character alphabet in books.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import os

# Size and context can be set from the environment (defaults are the original 0.8M, 64-character model),
# e.g. CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=192 CREDIT_CTX=256 for the 3M, 256-character model.
VOCAB, BATCH = 96, 12
CTX = int(os.environ.get("CREDIT_CTX", 64))
LAYERS = int(os.environ.get("CREDIT_LAYERS", 4))
HEADS = int(os.environ.get("CREDIT_HEADS", 4))
DIM = int(os.environ.get("CREDIT_DIM", 128))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv, self.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.mlp = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(DIM, dim=2)
        q, k, v = (z.view(b, t, HEADS, DIM // HEADS).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, DIM))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, DIM), nn.Embedding(CTX, DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.ln, self.head = nn.LayerNorm(DIM), nn.Linear(DIM, VOCAB, bias=False)

    def forward(self, idx):
        return self.head(self.ln(self.blocks(self.tok(idx) + self.pos.weight[: idx.shape[-1]])))


def layer_norm(x, w, b):
    return F.layer_norm(x, (DIM,)) * w[:, None] + b[:, None]


def linear(x, w, b):
    return torch.baddbmm(b[:, None], x, w)


class BatchedTinyGPT(nn.Module):
    """n independent TinyGPTs with their weights stacked along a leading axis, so one pass trains all of them."""

    def __init__(self, n):
        super().__init__()

        def weight(*shape):
            return nn.Parameter(0.02 * torch.randn(n, *shape))

        def const(value, size):
            return nn.Parameter(torch.full((n, size), value))

        self.tok, self.pos = weight(VOCAB, DIM), weight(CTX, DIM)
        self.layers = nn.ModuleList(
            nn.ParameterDict({
                "ln1_w": const(1.0, DIM), "ln1_b": const(0.0, DIM),
                "qkv_w": weight(DIM, 3 * DIM), "qkv_b": const(0.0, 3 * DIM),
                "proj_w": weight(DIM, DIM), "proj_b": const(0.0, DIM),
                "ln2_w": const(1.0, DIM), "ln2_b": const(0.0, DIM),
                "fc_w": weight(DIM, 4 * DIM), "fc_b": const(0.0, 4 * DIM),
                "out_w": weight(4 * DIM, DIM), "out_b": const(0.0, DIM),
            })
            for _ in range(LAYERS)
        )
        self.lnf_w, self.lnf_b = const(1.0, DIM), const(0.0, DIM)
        self.head = weight(DIM, VOCAB)

    def forward(self, idx):  # idx: (n, batch, context) -> logits: (n, batch, context, vocab)
        n, b, t = idx.shape
        models = torch.arange(n, device=idx.device)[:, None, None]
        x = (self.tok[models, idx] + self.pos[:, None, :t]).reshape(n, b * t, DIM)
        for p in self.layers:
            q, k, v = linear(layer_norm(x, p["ln1_w"], p["ln1_b"]), p["qkv_w"], p["qkv_b"]).split(DIM, dim=2)
            q, k, v = (z.reshape(n * b, t, HEADS, DIM // HEADS).transpose(1, 2) for z in (q, k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + linear(y.transpose(1, 2).reshape(n, b * t, DIM), p["proj_w"], p["proj_b"])
            h = F.gelu(linear(layer_norm(x, p["ln2_w"], p["ln2_b"]), p["fc_w"], p["fc_b"]))
            x = x + linear(h, p["out_w"], p["out_b"])
        return torch.bmm(layer_norm(x, self.lnf_w, self.lnf_b), self.head).reshape(n, b, t, VOCAB)


def copy_into_batch(batched, i, single):
    """Copy a TinyGPT's weights into slot i of a BatchedTinyGPT (Linear weights are stored transposed)."""
    with torch.no_grad():
        batched.tok[i].copy_(single.tok.weight)
        batched.pos[i].copy_(single.pos.weight)
        for p, block in zip(batched.layers, single.blocks):
            for name, ln in (("ln1", block.ln1), ("ln2", block.ln2)):
                p[name + "_w"][i].copy_(ln.weight)
                p[name + "_b"][i].copy_(ln.bias)
            for name, lin in (("qkv", block.qkv), ("proj", block.proj), ("fc", block.mlp[0]), ("out", block.mlp[2])):
                p[name + "_w"][i].copy_(lin.weight.T)
                p[name + "_b"][i].copy_(lin.bias)
        batched.lnf_w[i].copy_(single.ln.weight)
        batched.lnf_b[i].copy_(single.ln.bias)
        batched.head[i].copy_(single.head.weight.T)
