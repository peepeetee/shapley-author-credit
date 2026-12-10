"""Intervals for the gradient methods: influence functions, LoGra and TRAK (one model) recomputed on several
all-author models, each fine-tuned from the shared base model with its own batches (as training runs differ).
Writes run/methods_grad_runs.pt: {method: (models, authors, texts)} and prints each method's misallocated
fraction against the run's exact-Shapley truth, mean and 95% t-interval over the models.

    python gradient_intervals.py data.pt run12x [--models 5]
"""
import argparse
import os
import time
from pathlib import Path

import torch

from coalitions import CoalitionSampler, fine_tune, held_out_windows
from credit import mean_ci, misallocated, shapley, total_credit
from heldout import per_author
from influence import author_influence
from logra import author_logra
from model import CTX, TinyGPT
from trak import author_trak, slot


def windows_for(data, names, total, minimum, device):
    g = torch.Generator().manual_seed(0)
    sizes = [len(data["train"][a]) for a in names]
    out = []
    for a, size in zip(names, sizes):
        starts = torch.randint(size - CTX - 1, (max(minimum, round(total * size / sum(sizes))),), generator=g)
        out.append(data["train"][a].long()[starts[:, None] + torch.arange(CTX + 1)].to(device))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--models", type=int, default=5)
    args = p.parse_args()
    device = os.environ.get("CREDIT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.data)
    run = Path(args.run)
    saved = torch.load(run / "utility.pt")
    names = saved["authors"]
    n = len(names)
    truth = total_credit(shapley(saved["held_out"].double().mean(0)))

    held, owner = held_out_windows(data, names, device)
    owner = owner.cpu()
    w_if = windows_for(data, names, 256, 8, device)      # as heldout.py
    w_trak = windows_for(data, names, 2048, 32, device)  # as trak.py
    base = TinyGPT().to(device)
    base.load_state_dict(torch.load(run / "base.pt", map_location=device))
    sampler = CoalitionSampler([data["train"][a] for a in names], device)
    gen = torch.Generator(device=device).manual_seed(2000)
    batch = fine_tune(base, [(1 << n) - 1] * args.models, sampler, 500, gen, device)

    results = {"influence functions": [], "LoGra": [], "TRAK, 1 model": []}
    for m in range(args.models):
        t0 = time.time()
        model = slot(batch, m)
        cpu_model = slot(batch, m).cpu()  # influence functions and LoGra use float64, which MPS lacks
        w_cpu, held_cpu = [w.cpu() for w in w_if], held.cpu()
        results["influence functions"].append(per_author(author_influence(cpu_model, w_cpu, held_cpu, prompt=1), owner, n))
        results["LoGra"].append(per_author(author_logra(cpu_model, w_cpu, held_cpu, 1), owner, n))
        results["TRAK, 1 model"].append(per_author(author_trak([model], w_trak, held, 1024, seed=300 + m), owner, n))
        print(f"model {m}: {time.time() - t0:.0f} s", flush=True)
    stacked = {k: torch.stack(v) for k, v in results.items()}
    torch.save(stacked, run / "methods_grad_runs.pt")
    for name, c in stacked.items():
        errs = torch.tensor([float(misallocated(total_credit(x.double()), truth)) for x in c])
        mean, half = mean_ci(errs)
        print(f"{name:<22} misallocated {float(mean):.3f} +/- {float(half):.3f}  (per model: "
              + ", ".join(f"{float(e):.3f}" for e in errs) + ")")


if __name__ == "__main__":
    main()
