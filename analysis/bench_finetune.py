"""Time one coalition fine-tune on this computer and estimate the totals for 8, 10 and 12 authors.

The model matches nanoGPT's CPU demo: 4 layers, 4 heads, 128 dimensions, 64-character context, batch 12.
Each coalition is assumed to be fine-tuned for STEPS steps (default 500; pass another number to change it).

    python bench_finetune.py          # 500 steps per fine-tune
    python bench_finetune.py 1000     # 1000 steps per fine-tune

It takes one to two minutes and briefly uses every CPU core.
"""
import os
import sys
import time

import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

VOCAB, CTX, BATCH, LAYERS, HEADS, DIM = 100, 64, 12, 4, 4, 128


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


def make_step(device):
    """Return a function that runs one training step, after a short warm-up."""
    torch.manual_seed(0)
    model = TinyGPT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    data = torch.randint(VOCAB, (BATCH, CTX + 1), device=device)

    def step():
        logits = model(data[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), data[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(10):
        step()
    return step


def seconds_per_step(device, steps):
    step = make_step(device)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    sync()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    sync()
    return (time.perf_counter() - start) / steps


def _worker(steps, barrier, done):
    # One single-threaded fine-tune per core is usually faster overall than one multi-threaded fine-tune.
    torch.set_num_threads(1)
    step = make_step("cpu")
    barrier.wait()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    done.put(time.perf_counter() - start)


def parallel_steps_per_second(procs, steps):
    # Cores differ in speed (performance vs efficiency cores), so add up each worker's own rate,
    # as a queue of fine-tunes would keep every core busy.
    ctx = mp.get_context("spawn")
    barrier, done = ctx.Barrier(procs + 1), ctx.Queue()
    workers = [ctx.Process(target=_worker, args=(steps, barrier, done)) for _ in range(procs)]
    for w in workers:
        w.start()
    barrier.wait()
    rate = sum(steps / done.get() for _ in workers)
    for w in workers:
        w.join()
    return rate


def hours(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    cores = os.cpu_count() or 1
    print(f"PyTorch {torch.__version__}, {cores} logical CPU cores, {steps} steps per fine-tune\n")

    rates = {}  # seconds per fine-tune, on average, for each way of running them
    rates["CPU, one at a time"] = seconds_per_step("cpu", 100) * steps
    rates[f"CPU, {cores} at once"] = steps / parallel_steps_per_second(cores, 50)
    if torch.cuda.is_available():
        try:
            rates[f"GPU ({torch.cuda.get_device_name(0)})"] = seconds_per_step("cuda", 300) * steps
        except RuntimeError as err:
            print(f"GPU test failed ({err}).\nAn RTX 50-series card needs a PyTorch build for CUDA 12.8 or newer.\n")
    else:
        print("PyTorch sees no CUDA GPU. To test an NVIDIA GPU, install a CUDA build from pytorch.org.\n")

    for name, secs in rates.items():
        print(f"{name:<34} {secs:6.1f} s per fine-tune")

    # Fine-tunes: every non-empty coalition (the empty one is the shared base model),
    # plus 2 extra seeds for each of the n+1 leave-one-out models.
    print(f"\n{'authors':>7} {'fine-tunes':>10}  " + "  ".join(f"{name:>24}" for name in rates))
    for n in (8, 10, 12):
        count = 2**n - 1 + 2 * (n + 1)
        print(f"{n:>7} {count:>10,}  " + "  ".join(f"{hours(count * secs):>24}" for secs in rates.values()))


if __name__ == "__main__":
    main()
