"""Author-level TRAK (Park et al. 2023): attribution from randomly projected gradients, ensembled over models.

For each model m, every training window z_j and every text being credited gets a feature vector: the gradient
of its margin f(z) = sum_t log(p_t / (1 - p_t)) over its scored characters (p_t the probability of the true
next character), multiplied by a random Gaussian projection P (parameters x k). With Phi_m the training
features, TRAK's score for text o and training window j is

    tau(o, j) = mean_m [ phi_m(o) (Phi_m^T Phi_m)^-1 phi_m(j) ]  x  mean_m Q_m(j),   Q(j) = mean_t (1 - p_t),

the predicted rise in o's margin from training on z_j (Park et al. Eq. 14-16, with their one-step Newton
"Q" weighting). An author's credit is the sum over their sampled windows (sampled in proportion to their text,
as for influence functions and LoGra). To put it in the utility's units (mean log-likelihood per character),
each text's margin change is scaled by mean_t (1 - p_t) / T for that text, the first-order link between a
change in margin and a change in log-likelihood. Shares only depend on credit up to one overall factor.

The ensemble is M models fine-tuned on the full coalition from the shared base model, each with its own
fine-tuning batches, so TRAK's cost is M retrained models (M = 1 is the all-author model the gradient methods
already use).

    python trak.py data.pt run12 [--models 8] [--k 1024] [--windows 2048]   # writes run/methods_trak.pt
    python test_trak.py                                                    # check against retraining
"""
import argparse
import os
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import CTX, VOCAB, BatchedTinyGPT, TinyGPT


def trak_scores(train_features, train_q, test_features, ridge=1e-6):
    """TRAK scores (tests, train) from per-model features: lists over models of (train, k), (train,), (tests, k).
    ridge (times the mean diagonal of Phi^T Phi) only guards against a singular Phi^T Phi."""
    total = 0
    for phi, phi_test in zip(train_features, test_features):
        phi, phi_test = phi.cpu().double(), phi_test.cpu().double()  # MPS has no float64
        gram = phi.T @ phi
        gram += ridge * gram.diagonal().mean() * torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
        total = total + phi_test @ torch.linalg.solve(gram, phi.T)
    q = torch.stack([v.cpu().double() for v in train_q]).mean(0)
    return total / len(train_features) * q[None]


def slot(batched, m):
    """Model slot m of a BatchedTinyGPT as a one-model BatchedTinyGPT."""
    one = BatchedTinyGPT(1).to(batched.head.device)
    with torch.no_grad():
        for (_, p), (_, q) in zip(one.named_parameters(), batched.named_parameters()):
            p.copy_(q[m:m + 1])
    return one


def margins(model, x, start=0):
    """Each window's summed margin log(p / (1 - p)) over its characters from `start` on, and mean (1 - p)."""
    logits = model(x[None, :, :-1])[0]
    logp = F.log_softmax(logits, -1).gather(-1, x[:, 1:, None]).squeeze(-1)[:, start:]
    log1mp = torch.log1p(-logp.exp().clamp(max=1 - 1e-6))
    return (logp - log1mp).sum(1), (1 - logp.exp()).mean(1)


def projected_features(model, windows, k, seed, start=0, chunk=64, block=1 << 16):
    """Per-window margin gradients times one Gaussian projection (entries N(0, 1/k)), generated block by block
    from `seed` so it never has to be held whole: (windows, k), and each window's mean (1 - p)."""
    params = [p for p in model.parameters()]
    size = sum(p.numel() for p in params)
    device = windows.device
    feats, qs = [], []
    for c in windows.split(chunk):
        grads = torch.empty(len(c), size, device=device)
        for i in range(len(c)):
            f, q = margins(model, c[i:i + 1].long(), start)
            g = torch.autograd.grad(f.sum(), params)
            grads[i] = torch.cat([t.reshape(-1) for t in g])
            qs.append(q.detach())
        out = torch.zeros(len(c), k, device=device)
        gen = torch.Generator(device=device)
        for b, lo in enumerate(range(0, size, block)):
            hi = min(lo + block, size)
            gen.manual_seed(seed * 100003 + b)
            proj = torch.randn(hi - lo, k, generator=gen, device=device) / math.sqrt(k)
            out += grads[:, lo:hi] @ proj
        feats.append(out)
        if device.type == "mps":
            torch.mps.synchronize()  # long unsynced MPS queues abort Metal (see coalitions.train_base)
    return torch.cat(feats), torch.cat(qs)


def author_trak(models, author_windows, texts, k=1024, start=0, seed=0):
    """Author-level TRAK credit (authors, texts) in mean log-likelihood per character, for one-model
    BatchedTinyGPTs `models` (the ensemble)."""
    windows = torch.cat(author_windows).long()
    owner = torch.cat([torch.full((len(w),), i, device=windows.device) for i, w in enumerate(author_windows)])
    train_f, train_q, test_f, test_scale = [], [], [], []
    for m, model in enumerate(models):
        f, q = projected_features(model, windows, k, seed + m)
        train_f.append(f)
        train_q.append(q)
        f, q = projected_features(model, texts.long(), k, seed + m, start)
        test_f.append(f)
        test_scale.append(q / (texts.shape[1] - 1 - start))
    tau = trak_scores(train_f, train_q, test_f) * torch.stack(test_scale).cpu().double().mean(0)[:, None]
    owner = owner.cpu()
    return torch.stack([tau[:, owner == i].sum(1) for i in range(len(author_windows))]).cpu()  # (authors, texts)


def main():
    from coalitions import CoalitionSampler, fine_tune, held_out_windows
    from heldout import per_author

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--models", type=int, default=8, help="ensemble size (full-coalition fine-tunes)")
    p.add_argument("--k", type=int, default=1024, help="projection dimension")
    p.add_argument("--windows", type=int, default=2048, help="training windows sampled across authors")
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()
    device = os.environ.get("CREDIT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.data)
    run = Path(args.run)
    names = torch.load(run / "utility.pt")["authors"]
    n = len(names)

    held, owner = held_out_windows(data, names, device)
    g = torch.Generator().manual_seed(0)
    sizes = [len(data["train"][a]) for a in names]
    windows = []
    for a, size in zip(names, sizes):
        starts = torch.randint(size - CTX - 1, (max(32, round(args.windows * size / sum(sizes))),), generator=g)
        windows.append(data["train"][a].long()[starts[:, None] + torch.arange(CTX + 1)].to(device))

    t0 = time.time()
    full = BatchedTinyGPT(1)
    full.load_state_dict(torch.load(run / "full.pt", map_location="cpu"))
    full = full.to(device)
    methods = {"TRAK, 1 model": per_author(author_trak([full], windows, held, args.k), owner.cpu(), n)}
    print(f"TRAK on the all-author model: {time.time() - t0:.0f} s", flush=True)

    base = TinyGPT().to(device)
    base.load_state_dict(torch.load(run / "base.pt", map_location=device))
    sampler = CoalitionSampler([data["train"][a] for a in names], device)
    gen = torch.Generator(device=device).manual_seed(777)
    ensemble = fine_tune(base, [(1 << n) - 1] * args.models, sampler, args.steps, gen, device)
    models = [slot(ensemble, m) for m in range(args.models)]
    methods[f"TRAK, {args.models} models"] = per_author(author_trak(models, windows, held, args.k, seed=100),
                                                        owner.cpu(), n)
    print(f"TRAK with {args.models} models: {time.time() - t0:.0f} s in all", flush=True)
    torch.save(methods, run / "methods_trak.pt")
    for name, c in methods.items():
        print(f"{name:<16} own author's share of each text's positive credit: "
              + " ".join(f"{float(c[b, b].clamp(min=0) / c[:, b].clamp(min=0).sum().clamp(min=1e-300)):.2f}"
                         for b in range(n)))
    print(f"wrote {run / 'methods_trak.pt'}")


if __name__ == "__main__":
    main()
