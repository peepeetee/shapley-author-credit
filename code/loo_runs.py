"""Fresh leave-one-out runs, scored against an exact-Shapley truth from separate runs (Nov 18, 2026).

Each run fine-tunes the all-author model and the 12 leave-one-out models from the shared base model, with its own
training batches (generator seed 5000 + run), and scores held-out text as coalitions.py does. The truth is exact
Shapley on run12x's 11 runs, which share no batches with these. LOO averaged over k of the new runs is scored
for k = 1..R: the mean over random k-subsets, with the 2.5th and 97.5th percentiles.

    python loo_runs.py data.pt run12x --runs 20     # writes run/loo_runs.pt and run/loo_runs.json
"""
import argparse
import os
import json
import time
from pathlib import Path

import torch

from coalitions import CoalitionSampler, fine_tune, held_out_windows, score_by_author
from credit import misallocated, shapley, total_credit
from model import BatchedTinyGPT, TinyGPT, copy_into_batch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--subsets", type=int, default=500)
    args = p.parse_args()
    device = os.environ.get("CREDIT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    data, run = torch.load(args.data), Path(args.run)
    saved = torch.load(run / "utility.pt")
    names, held = saved["authors"], saved["held_out"].double()
    n = len(names)
    full = (1 << n) - 1
    masks = [full] + [full ^ (1 << i) for i in range(n)]

    base = TinyGPT().to(device)
    base.load_state_dict(torch.load(run / "base.pt", map_location=device))
    single = BatchedTinyGPT(1).to(device)
    copy_into_batch(single, 0, base)
    windows, owner = held_out_windows(data, names, device)
    base_held = score_by_author(single, windows, owner, n)[0]
    sampler = CoalitionSampler([data["train"][a] for a in names], device)

    out_file = run / "loo_runs.pt"
    tables = torch.load(out_file) if out_file.exists() else torch.zeros(0, len(masks), n)
    for r in range(len(tables), args.runs):
        t0 = time.time()
        gen = torch.Generator(device=device).manual_seed(5000 + r)
        at_once = int(os.environ.get("CREDIT_AT_ONCE", len(masks)))  # fewer at once for bigger models
        parts = []
        for i in range(0, len(masks), at_once):
            model = fine_tune(base, masks[i:i + at_once], sampler, 500, gen, device)
            parts.append(score_by_author(model, windows, owner, n) - base_held)
            del model
        gains = torch.cat(parts).double().cpu()
        tables = torch.cat([tables, gains[None]])
        torch.save(tables, out_file)
        print(f"run {r}: {time.time() - t0:.0f} s", flush=True)

    # LOO credit per run: full model minus each leave-one-out model, per held-out text
    loo = tables[:, :1] - tables[:, 1:]  # (runs, authors, texts)
    truth = total_credit(shapley(held.mean(0)))
    ones = torch.ones(n, held.shape[2], dtype=torch.float64)
    equal = float(misallocated(total_credit(ones), truth))
    single_err = torch.tensor([float(misallocated(total_credit(c), truth)) for c in loo])
    g = torch.Generator().manual_seed(0)
    result = {"runs": len(loo), "equal_split": equal, "truth_runs": len(held),
              "one_run": single_err.tolist(), "by_k": {}}
    print(f"\ntruth: exact Shapley on {len(held)} separate runs; equal split {equal:.3f}")
    print(f"{'k':>3}{'mean':>8}{'2.5%':>8}{'97.5%':>8}{'beats equal':>13}")
    for k in range(1, len(loo) + 1):
        errs = []
        for _ in range(args.subsets if k < len(loo) else 1):
            pick = torch.randperm(len(loo), generator=g)[:k]
            errs.append(float(misallocated(total_credit(loo[pick].mean(0)), truth)))
        e = torch.tensor(errs, dtype=torch.float64)
        lo, hi = torch.quantile(e, torch.tensor([0.025, 0.975], dtype=torch.float64))
        beats = float((e < equal).double().mean())
        result["by_k"][k] = {"mean": float(e.mean()), "lo": float(lo), "hi": float(hi), "beats_equal": beats}
        print(f"{k:>3}{e.mean():>8.3f}{lo:>8.3f}{hi:>8.3f}{beats:>13.0%}")
    (run / "loo_runs.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
