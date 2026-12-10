"""Three checks from the saved 12-author tables, no training (Nov 18, 2026).

1. Monte Carlo Shapley against a separate truth: for each run i, Monte Carlo (and one-run LOO and exact Shapley)
   uses run i's table only, and the truth is exact Shapley on the other runs' average.
2. LOO averaged over k = 1..5 runs, against a truth from 5 other runs (every split of the runs).
3. Banzhaf value as the target instead of Shapley: every method's misallocated fraction against exact Banzhaf.

    python extra_nov18.py data.pt run12x
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import torch

from credit import leave_one_out, mean_ci, misallocated, pay_by_volume, shapley, total_credit
from hypotheses import mc_errors


def banzhaf(utility):
    """Exact Banzhaf value: each author's marginal gain averaged uniformly over all coalitions of the others."""
    n = utility.shape[0].bit_length() - 1
    masks = torch.arange(1 << n)
    out = []
    for i in range(n):
        without = masks[(masks >> i) & 1 == 0]
        out.append((utility[without | (1 << i)] - utility[without]).mean(0))
    return torch.stack(out)


def ci(v):
    m, h = mean_ci(torch.as_tensor(v, dtype=torch.float64))
    return {"mean": float(m), "ci": float(h)}


def main():
    data, run = torch.load(sys.argv[1]), Path(sys.argv[2])
    saved = torch.load(run / "utility.pt")
    seeds, names = saved["held_out"].double(), saved["authors"]
    s, n, k = len(seeds), len(names), seeds.shape[2]
    out = {"runs": s}

    # 1. Leave-one-run-out truth
    full = (1 << n) - 1
    budgets = sorted({min(m * (n + 1), full) for m in (1, 2, 3, 4, 6, 8, 12, 20, 40)} | {full})
    curves, loo1, exact1 = [], [], []
    for i in range(s):
        others = [j for j in range(s) if j != i]
        truth = total_credit(shapley(seeds[others].mean(0)))
        curves.append(mc_errors(seeds[i], truth, budgets, 50, torch.Generator().manual_seed(1000 + i)))
        loo1.append(float(misallocated(total_credit(leave_one_out(seeds[i])), truth)))
        exact1.append(float(misallocated(total_credit(shapley(seeds[i])), truth)))
    curves = torch.stack(curves)
    m, h = mean_ci(curves)
    out["separate_truth"] = {"budgets": budgets, "monte_carlo": {"mean": m.tolist(), "ci": h.tolist()},
                             "loo_one_run": ci(loo1), "exact_one_run": ci(exact1)}
    print(f"1. Truth from the other {s - 1} runs. One-run LOO {ci(loo1)['mean']:.3f} +/- {ci(loo1)['ci']:.3f}, "
          f"one-run exact Shapley {ci(exact1)['mean']:.3f} +/- {ci(exact1)['ci']:.3f}")
    for b, a, c in zip(budgets, m.tolist(), h.tolist()):
        print(f"   Monte Carlo at {b:>5} models: {a:.3f} +/- {c:.3f}")

    # 2. LOO averaged over k runs, truth from 5 separate runs
    half = 5
    by_k = {kk: [] for kk in range(1, half + 1)}
    equal = []
    ones = torch.ones(n, k, dtype=torch.float64)
    for a in combinations(range(s), half):
        b = [j for j in range(s) if j not in a][:half]
        truth = total_credit(shapley(seeds[b].mean(0)))
        equal.append(float(misallocated(total_credit(ones), truth)))
        for kk in by_k:  # averaged over every choice of k runs from this half, so no run is favoured
            errs = [float(misallocated(total_credit(leave_one_out(seeds[list(c)].mean(0))), truth))
                    for c in combinations(a, kk)]
            by_k[kk].append(sum(errs) / len(errs))
    eq = torch.tensor(equal)
    out["loo_by_runs"] = {}
    print(f"2. LOO averaged over k runs vs a 5-run separate truth ({len(eq)} splits); equal split {eq.mean():.3f}")
    for kk, v in by_k.items():
        v = torch.tensor(v, dtype=torch.float64)
        lo, hi = torch.quantile(v, torch.tensor([0.025, 0.975], dtype=torch.float64))
        beats = float((v < eq).double().mean())
        out["loo_by_runs"][kk] = {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "beats_equal": beats}
        print(f"   k={kk}: {v.mean():.3f} (95% of splits {lo:.3f}-{hi:.3f}), beats equal split in {beats:.0%}")

    # 3. Banzhaf as the target
    u = seeds.mean(0)
    bz = total_credit(banzhaf(u))
    sh = total_credit(shapley(u))
    sizes = [len(data["train"][a]) for a in names]
    methods = {"pay-by-volume": pay_by_volume(sizes)[:, None].expand(n, k).double(), "equal split": ones,
               "exact Shapley": shapley(u), "leave-one-out (runs averaged)": leave_one_out(u)}
    for f in ("methods_held.pt", "methods_trak.pt"):
        if (run / f).exists():
            methods.update({kname: c.double() for kname, c in torch.load(run / f).items()})
    out["banzhaf"] = {"shares": (bz.clamp(min=0) / bz.clamp(min=0).sum()).tolist(), "methods": {}}
    print("3. Against exact Banzhaf (misallocated; against Shapley in brackets)")
    rows = []
    for name, c in methods.items():
        vb, vs = float(misallocated(total_credit(c), bz)), float(misallocated(total_credit(c), sh))
        out["banzhaf"]["methods"][name] = {"vs_banzhaf": vb, "vs_shapley": vs}
        rows.append((vb, name, vs))
    loo_one = [float(misallocated(total_credit(leave_one_out(t)), bz)) for t in seeds]
    out["banzhaf"]["methods"]["leave-one-out (one run)"] = {"vs_banzhaf": ci(loo_one)}
    rows.append((ci(loo_one)["mean"], f"leave-one-out (one run, +/- {ci(loo_one)['ci']:.3f})", float("nan")))
    for vb, name, vs in sorted(rows):
        print(f"   {name:<40} {vb:.3f}  [{vs:.3f}]")
    print("   Banzhaf shares: " + ", ".join(f"{a} {x:.3f}" for a, x in zip(names, out["banzhaf"]["shares"])))
    (run / "extra_nov18.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
