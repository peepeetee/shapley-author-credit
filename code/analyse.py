"""Print the study's credit tables from a finished run.

    python analyse.py data.pt run

Shapley on the seed-averaged utility is the ground truth. For each method it prints every author's revenue
share and credit ratio (method share / Shapley share), then the misallocated fraction and top-author
agreement per method (H1), Monte Carlo Shapley's error at multiples of leave-one-out's cost (H3), and how
pooling each pseudo-author pair changes their credit.
"""
import sys
from pathlib import Path

import torch

from credit import (effort_curve, leave_one_out, mean_ci, merge_authors, misallocated, monte_carlo_shapley,
                    pay_by_volume, shapley, shares, top_author_agreement, total_credit)
from coalitions import PROMPT
from influence import author_influence
from logra import author_logra
from model import CTX, BatchedTinyGPT
from similarity import similarity_credit


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    data = torch.load(sys.argv[1])
    saved = torch.load(Path(sys.argv[2]) / "utility.pt")
    seeds, names = saved["utility"].double(), saved["authors"]
    n, k = len(names), seeds.shape[2]
    u = seeds.mean(0)
    exact = shapley(u)
    budget = 3 * (n + 1)
    mc, cost = monte_carlo_shapley(u, 10_000, torch.Generator().manual_seed(0))
    within = max(t for t, c in enumerate(cost) if c <= budget) if cost[0] <= budget else None
    methods = {"leave-one-out": leave_one_out(u),
               "pay-by-volume": pay_by_volume([len(data["train"][a]) for a in names])[:, None].expand(n, k)
                                * u[-1].clamp(min=0).sum() / k}
    if within is not None:
        methods[f"Monte Carlo ({cost[within]} models)"] = mc[within]
    outputs = torch.load(Path(sys.argv[2]) / "outputs.pt")["outputs"]
    methods["text similarity"] = similarity_credit([data["train"][a] for a in names], outputs[:, PROMPT:])
    if (Path(sys.argv[2]) / "full.pt").exists():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        full = BatchedTinyGPT(1)
        full.load_state_dict(torch.load(Path(sys.argv[2]) / "full.pt", map_location="cpu"))
        g = torch.Generator().manual_seed(0)
        sizes = [len(data["train"][a]) for a in names]
        windows = []  # training windows sampled in proportion to each author's text
        for a, size in zip(names, sizes):
            starts = torch.randint(size - CTX - 1, (max(8, round(256 * size / sum(sizes))),), generator=g)
            windows.append(data["train"][a].long()[starts[:, None] + torch.arange(CTX + 1)].to(device))
        methods["influence functions"] = author_influence(full.to(device), windows, outputs.to(device)).cpu().double()
        methods["LoGra"] = author_logra(full, windows, outputs.to(device), PROMPT).double()
        if "held_out" in saved:  # LoGra on real held-out text, which the model did not generate itself
            texts = [data["held_out"][a].long() for a in names]
            held_windows = torch.cat([t[torch.randint(len(t) - CTX - 1, (16,), generator=g)[:, None]
                                        + torch.arange(CTX + 1)] for t in texts]).to(device)
            per_window = author_logra(full, windows, held_windows, 1).double()  # scores every position
            held_logra = per_window.view(n, n, 16).mean(2)  # (authors, held-out author)

    torch.save({m: c.cpu() for m, c in methods.items()}, Path(sys.argv[2]) / "methods.pt")  # for hypotheses.py
    share_by_seed = torch.stack([shares(total_credit(shapley(s))) for s in seeds])
    mean, half = mean_ci(share_by_seed)
    print(f"{n} authors, {k} outputs, {len(seeds)} seeds\n")
    print(f"{'author':<12} {'Shapley share':>17}" + "".join(f"{m[:16]:>18}" for m in methods))
    for a, name in enumerate(names):
        row = f"{name:<12} {mean[a]:>9.3f} +/- {half[a]:.3f}"
        for credits in methods.values():
            ratio = float(shares(total_credit(credits))[a] / shares(total_credit(exact))[a])
            row += f"{float(shares(total_credit(credits))[a]):>11.3f} (x{ratio:.2f})"
        print(row)

    print(f"\n{'method':<28} {'misallocated':>12} {'top author':>11}")
    equal = torch.ones(n, k, dtype=torch.float64)
    for name, credits in {**methods, "equal split": equal}.items():
        wrong = float(misallocated(total_credit(credits), total_credit(exact)))
        varies = not torch.allclose(credits, credits[:, :1].expand_as(credits))  # same split for every output?
        agree = float(top_author_agreement(credits, exact)) if varies else float("nan")
        print(f"{name:<28} {wrong:>12.3f} {agree:>11.2f}")

    budgets = sorted({min(m * (n + 1), (1 << n) - 1) for m in (1, 2, 3, 5, 10, 25)} | {(1 << n) - 1})
    curve = effort_curve(u, budgets, repeats=20)
    print(f"\nMonte Carlo Shapley error by budget (leave-one-out: "
          f"{float(misallocated(total_credit(leave_one_out(u)), total_credit(exact))):.3f} at {n + 1} models)")
    for b, err in zip(budgets, curve.tolist()):
        print(f"  {b:>6} models  {err:.3f}")

    if "held_out" in saved:
        held = saved["held_out"].double().mean(0)  # (coalitions, authors)
        print("\nOverlap: gain on each author's held-out text (columns) from fine-tuning on one author (rows)")
        print(" " * 12 + "".join(f"{b[:9]:>10}" for b in names))
        for a, name in enumerate(names):
            print(f"{name:<12}" + "".join(f"{float(v):>10.3f}" for v in held[1 << a]))
        if "held_logra" in locals():
            truth = leave_one_out(held)
            corr = torch.corrcoef(torch.stack([held_logra.flatten(), truth.flatten()]))[0, 1]
            print(f"LoGra on held-out text vs leave-one-out retraining on it: correlation {float(corr):.2f}")
        second = shapley(held.sum(1))
        print(f"Second utility (held-out text): Shapley shares differ from the outputs' by "
              f"{float(misallocated(second, total_credit(exact))):.3f} of revenue")

    for name in names:
        if name.endswith("_a") and name[:-1] + "b" in names:
            i, j = names.index(name), names.index(name[:-1] + "b")
            pooled, players = merge_authors(u, i, j)
            together = float(total_credit(shapley(pooled))[players.index(i)])
            apart = float(total_credit(exact)[i] + total_credit(exact)[j])
            print(f"\n{name[:-2]}: Shapley credit {apart:.3f} as two pseudo-authors, {together:.3f} pooled")


if __name__ == "__main__":
    main()
