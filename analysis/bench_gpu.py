"""Time coalition fine-tunes on an NVIDIA GPU and estimate the totals for 8, 10 and 12 authors.

Same model as bench_finetune.py: 4 layers, 4 heads, 128 dimensions, 64-character context, batch 12.
It times two ways of using the GPU:
  1. one fine-tune at a time, and
  2. many coalitions at once, trained as one batched model in which each coalition keeps its own weights.
A model this small leaves most of the GPU idle, so the second way is where a GPU pays off.

In WSL (Ubuntu), from the folder holding this file:
    sudo apt install python3-venv                # only if the next line says venv is missing
    python3 -m venv ~/torch-env
    ~/torch-env/bin/pip install torch
    ~/torch-env/bin/python bench_gpu.py          # 500 steps per fine-tune
    ~/torch-env/bin/python bench_gpu.py 1000     # 1000 steps per fine-tune
Windows' Downloads folder is /mnt/c/Users/<your user name>/Downloads inside WSL.
"""
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, CTX, BATCH, LAYERS, HEADS, DIM = 100, 64, 12, 4, 4, 128
AT_ONCE = (8, 32, 64, 128)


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
        return self.head(self.ln(self.blocks(self.tok(idx) + self.pos.weight)))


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


def batched_matches_separate(device):
    torch.manual_seed(0)
    singles = [TinyGPT().to(device) for _ in range(3)]
    batched = BatchedTinyGPT(3).to(device)
    for i, single in enumerate(singles):
        copy_into_batch(batched, i, single)
    idx = torch.randint(VOCAB, (3, BATCH, CTX), device=device)
    with torch.no_grad():
        out = batched(idx)
        return all(torch.allclose(out[i], s(idx[i]), atol=1e-4, rtol=1e-4) for i, s in enumerate(singles))


def make_step(model, data):
    """One training step. data is (batch, context+1) for TinyGPT or (n, batch, context+1) for BatchedTinyGPT."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs, targets = data[..., :-1], data[..., 1:]
    n = data.shape[0] if data.dim() == 3 else 1

    def step():
        losses = F.cross_entropy(model(inputs).reshape(-1, VOCAB), targets.reshape(-1), reduction="none")
        # Sum each model's own mean loss, so every model gets exactly the gradient it would get alone.
        loss = losses.view(n, -1).mean(1).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return step


def seconds_per_step(model, data, steps):
    step = make_step(model, data)
    sync = torch.cuda.synchronize if data.is_cuda else (lambda: None)
    for _ in range(5):
        step()
    sync()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    sync()
    return (time.perf_counter() - start) / steps


def duration(seconds):
    if seconds < 60:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 3600 else f"{seconds / 3600:.1f} h"


def run(device, steps, timed_steps=(200, 30)):
    print("Batched model matches separate models:", "yes" if batched_matches_separate(device) else "NO")
    rates = {}  # average seconds per fine-tune for each way of running them
    torch.manual_seed(0)
    data = torch.randint(VOCAB, (BATCH, CTX + 1), device=device)
    rates["1 at a time"] = seconds_per_step(TinyGPT().to(device), data, timed_steps[0]) * steps
    for n in AT_ONCE:
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            data = torch.randint(VOCAB, (n, BATCH, CTX + 1), device=device)
            rates[f"{n} at once"] = seconds_per_step(BatchedTinyGPT(n).to(device), data, timed_steps[1]) * steps / n
        except torch.cuda.OutOfMemoryError:
            print(f"{n} at once: out of GPU memory, so stopping there")
            break
        if device == "cuda":
            print(f"{n} at once used {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of GPU memory")

    print()
    for name, secs in rates.items():
        print(f"{name:<12} {secs:6.2f} s per fine-tune")
    # Fine-tunes: every non-empty coalition (the empty one is the shared base model),
    # plus 2 extra seeds for each of the n+1 leave-one-out models.
    print(f"\n{'authors':>7} {'fine-tunes':>10}" + "".join(f"{name:>13}" for name in rates))
    for n in (8, 10, 12):
        count = 2**n - 1 + 2 * (n + 1)
        print(f"{n:>7} {count:>10,}" + "".join(f"{duration(count * secs):>13}" for secs in rates.values()))


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    print(f"PyTorch {torch.__version__}, {steps} steps per fine-tune")
    if not torch.cuda.is_available():
        print("PyTorch sees no CUDA GPU. In WSL, `pip install torch` gets a CUDA build;"
              " on Windows, use the CUDA install command from pytorch.org.")
        return
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    try:
        run("cuda", steps)
    except RuntimeError as err:
        print(f"\nGPU run failed: {err}\nAn RTX 50-series GPU needs a PyTorch build for CUDA 12.8 or newer.")


if __name__ == "__main__":
    main()
