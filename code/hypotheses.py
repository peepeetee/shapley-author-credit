"""The hypothesis tests (H1 to H4), with 95% intervals over seeds, saved as one JSON file for figures.py
and the report.

    python hypotheses.py data.pt run            # writes run/results.json and prints a summary
    python hypotheses.py data.pt run --held     # the same on held-out text (needs heldout.py first):
                                                # writes run/results_held.json
    python hypotheses.py data.pt run --held --netting per-text --out results_held_pertext.json
                                                # revenue netted text by text instead of over all texts

Ground truth is exact Shapley on the seed-averaged utility, as in analyse.py. A method that retrains
models (leave-one-out, Monte Carlo Shapley, and exact Shapley itself) is also run on each seed's table
alone, as a practitioner with one training run would, and its error against the ground truth is averaged
over seeds with a t-interval. Methods that need no retraining (pay-by-volume, equal split, similarity) or
one model (influence functions, LoGra, read from run/methods.pt, which analyse.py saves) have one value.

H1  leave-one-out under-credits authors whose style overlaps others': per-group credit ratios, and the
    rank correlation between each author's overlap and leave-one-out's share minus Shapley's.
H2  influence functions and LoGra follow leave-one-out: their agreement with it and with Shapley.
H3  Monte Carlo Shapley beats leave-one-out at a few times its cost: error by budget, per seed.
H4  text similarity is the least accurate: every method's misallocated fraction, plus a random baseline.
"""
import json
import sys
from pathlib import Path

import torch

from credit import (leave_one_out, mean_ci, merge_authors, misallocated, monte_carlo_shapley, pay_by_volume,
                    shapley, shares, top_author_agreement, total_credit)

# Groups named in the proposal; authors missing from a run are skipped.
GROUPS = {"pseudo-authors": ["austen_a", "austen_b"],
          "Victorian cluster": ["dickens", "trollope", "eliot"],
          "Brontes": ["anne", "charlotte", "emily"],
          "distinct styles": ["shakespeare", "whitman", "twain", "doyle"]}


def ci(values):
    """{"mean": ..., "ci": ...} over dim 0, as lists or floats."""
    mean, half = mean_ci(torch.as_tensor(values, dtype=torch.float64))
    return {"mean": mean.tolist(), "ci": half.tolist()}


def spearman(x, y):
    rank = lambda v: torch.argsort(torch.argsort(torch.as_tensor(v, dtype=torch.float64))).double()  # noqa: E731
    return float(torch.corrcoef(torch.stack([rank(x), rank(y)]))[0, 1])


def mc_errors(u, truth, budgets, repeats, generator):
    """Misallocated fraction of Monte Carlo Shapley on table u against truth, per budget, averaged over repeats."""
    orders = 400  # enough to reach every budget used here; extra orders past a budget are not counted
    out = torch.zeros(len(budgets), dtype=torch.float64)
    for _ in range(repeats):
        estimates, cost = monte_carlo_shapley(u, orders, generator)
        for b, budget in enumerate(budgets):
            fits = [t for t, c in enumerate(cost) if c <= budget]
            out[b] += misallocated(total_credit(estimates[fits[-1]]), truth) if fits else float("nan")
    return out / repeats


def per_text_total(credits):
    """Netting rule "per-text": each text earns the same revenue, split by that text's positive credit,
    so negative credit is clipped text by text. Returns the resulting shares, which shares() leaves unchanged."""
    return shares(credits).mean(-1) if credits.dim() > 1 else shares(credits)


def clip_sum_total(credits):
    """Netting rule "clip-sum": negative credit clipped text by text, then summed (texts weighted by credit)."""
    return credits.clamp(min=0).sum(-1) if credits.dim() > 1 else credits.clamp(min=0)


NETTING = {"total": total_credit, "per-text": per_text_total, "clip-sum": clip_sum_total}


def parse_args():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--held", action="store_true", help="credit held-out text (needs heldout.py first)")
    p.add_argument("--netting", choices=list(NETTING), default="total",
                   help="total (default, the report's rule): sum credit over texts, then clip negative totals;"
                        " per-text: clip each text's negative credit and give each text equal revenue;"
                        " clip-sum: clip each text's negative credit, then sum")
    p.add_argument("--extra", action="append", default=[],
                   help="another methods file in the run folder (e.g. methods_trak.pt) whose methods are added")
    p.add_argument("--out", help="results file name in the run folder (default results.json / results_held.json)")
    return p.parse_args()


def main():
    global total_credit
    args = parse_args()
    held_mode = args.held
    total_credit = NETTING[args.netting]  # every revenue figure below nets credit with this rule
    data = torch.load(args.data)
    run = Path(args.run)
    saved = torch.load(run / "utility.pt")
    # --held: each author's held-out text is one output, and the methods come from heldout.py
    seeds, names = saved["held_out" if held_mode else "utility"].double(), saved["authors"]
    methods_file, results_file = ("methods_held.pt", "results_held.json") if held_mode else ("methods.pt", "results.json")
    results_file = args.out or results_file
    n, k = len(names), seeds.shape[2]
    u = seeds.mean(0)
    exact = shapley(u)
    truth = total_credit(exact)
    truth_shares = shares(truth)
    sizes = [len(data["train"][a]) for a in names]
    r = {"authors": names, "seeds": len(seeds), "outputs": k, "sizes": sizes}

    # Ground truth and its own seed noise
    per_seed_shapley = [shapley(s) for s in seeds]
    r["shapley_share"] = ci(torch.stack([shares(total_credit(p)) for p in per_seed_shapley]))
    r["shapley_share_pooled_seeds"] = truth_shares.tolist()

    # Methods: one value each
    methods = {"pay-by-volume": pay_by_volume(sizes)[:, None].expand(n, k).double(),
               "equal split": torch.ones(n, k, dtype=torch.float64)}
    if (run / methods_file).exists():
        for name, c in torch.load(run / methods_file).items():
            if name in ("text similarity", "influence functions", "LoGra"):
                methods[name] = c.double()
    for extra in args.extra:
        for name, c in torch.load(run / extra).items():
            methods[name] = c.double()
    loo_avg = leave_one_out(u)
    methods["leave-one-out (seed-averaged)"] = loo_avg
    table = {}
    for name, c in methods.items():
        table[name] = {"misallocated": float(misallocated(total_credit(c), truth)),
                       "shares": shares(total_credit(c)).tolist()}
        if not torch.allclose(c, c[:, :1].expand_as(c)):
            table[name]["top_author"] = float(top_author_agreement(c, exact))
    # Retraining methods, one seed at a time
    loo_seed = [leave_one_out(s) for s in seeds]
    table["leave-one-out"] = {
        "misallocated": ci([float(misallocated(total_credit(c), truth)) for c in loo_seed]),
        "top_author": ci([float(top_author_agreement(c, exact)) for c in loo_seed]),
        "shares": ci(torch.stack([shares(total_credit(c)) for c in loo_seed]))}
    table["exact Shapley, one seed"] = {
        "misallocated": ci([float(misallocated(total_credit(c), truth)) for c in per_seed_shapley]),
        "top_author": ci([float(top_author_agreement(c, exact)) for c in per_seed_shapley])}
    g = torch.Generator().manual_seed(0)
    gamma = -torch.log(torch.rand(2000, n, generator=g, dtype=torch.float64))  # Dirichlet(1,...,1) via exponentials
    random_shares = gamma / gamma.sum(1, keepdim=True)
    table["random split"] = {"misallocated": float(0.5 * (random_shares - truth_shares).abs().sum(1).mean())}
    r["methods"] = table

    # H1: who leave-one-out under-credits
    overlap = None
    if "held_out" in saved:
        held = saved["held_out"].double().mean(0)
        r["overlap_matrix"] = [held[1 << a].tolist() for a in range(n)]  # row: trained on a; column: text of b
        # How much the other authors' one-author models help author b's held-out text, relative to b's own model
        overlap = [float(torch.stack([held[1 << a, b] for a in range(n) if a != b]).mean() / held[1 << b, b])
                   for b in range(n)]
        r["overlap"] = overlap
        second = shapley(held.sum(1))
        r["second_utility"] = {"shares": shares(second).tolist(),
                               "differs_from_outputs": float(misallocated(second, truth))}
    loo_share_seed = torch.stack([shares(total_credit(c)) for c in loo_seed])
    gap = loo_share_seed - truth_shares  # positive: leave-one-out over-credits
    r["h1"] = {"share_gap_per_author": ci(gap), "groups": {}}
    for group, members in GROUPS.items():
        idx = [names.index(m) for m in members if m in names]
        if idx:
            loo_g, shap_g = loo_share_seed[:, idx].sum(1), truth_shares[idx].sum()
            r["h1"]["groups"][group] = {"authors": [names[i] for i in idx], "shapley_share": float(shap_g),
                                        "loo_share": ci(loo_g), "ratio": ci(loo_g / shap_g)}
    if overlap is not None:
        r["h1"]["spearman_overlap_vs_gap"] = spearman(overlap, gap.mean(0).tolist())

    # H2: do the gradient methods track leave-one-out or Shapley?
    loo_shares = shares(total_credit(loo_avg))
    r["h2"] = {name: {"misallocated_vs_loo": float(0.5 * (shares(total_credit(methods[name])) - loo_shares).abs().sum()),
                      "misallocated_vs_shapley": table[name]["misallocated"]}
               for name in ("influence functions", "LoGra") if name in methods}

    # H3: Monte Carlo Shapley's error by budget, run on each seed's table alone
    full = (1 << n) - 1
    budgets = sorted({min(m * (n + 1), full) for m in (1, 2, 3, 4, 6, 8, 12, 20, 40)} | {full})
    # Monte Carlo gets its own generator per seed, so that changes elsewhere cannot move its draws, and 50
    # repeats: with 10, reseeding alone moved the crossover with leave-one-out from 27 to 36 models (Nov 2).
    curves = torch.stack([mc_errors(s, truth, budgets, 50, torch.Generator().manual_seed(1000 + i))
                          for i, s in enumerate(seeds)])
    loo_err = torch.tensor([float(misallocated(total_credit(c), truth)) for c in loo_seed])
    r["h3"] = {"budgets": budgets, "monte_carlo": ci(curves), "leave_one_out": ci(loo_err),
               "leave_one_out_models": n + 1}
    beats = [b for b, m in zip(budgets, curves.mean(0).tolist()) if m < float(loo_err.mean())]
    r["h3"]["smallest_budget_beating_loo"] = beats[0] if beats else None

    # Pooling and splitting
    r["pooling"] = {}
    for name in names:
        if name.endswith("_a") and name[:-1] + "b" in names:
            i, j = names.index(name), names.index(name[:-1] + "b")
            split, pooled = [], []
            for s in seeds:
                p, players = merge_authors(s, i, j)
                pooled.append(float(total_credit(shapley(p))[players.index(i)]))
                t = total_credit(shapley(s))
                split.append(float(t[i] + t[j]))
            r["pooling"][name[:-2]] = {"split": ci(split), "pooled": ci(pooled),
                                       "pooled_minus_split": ci([a - b for a, b in zip(pooled, split)])}

    r["utility"] = "held-out text" if held_mode else "generated outputs"
    r["netting"] = args.netting
    (run / results_file).write_text(json.dumps(r, indent=1))
    print(f"{n} authors, {k} outputs ({r['utility']}), {len(seeds)} seeds; wrote {run / results_file}\n")
    print(f"{'method':<32}{'misallocated':>18}{'top author':>18}")
    for name, row in table.items():
        m, t = row["misallocated"], row.get("top_author")
        fmt = lambda v: (f"{v['mean']:.3f} +/- {v['ci']:.3f}" if isinstance(v, dict) else f"{v:.3f}")  # noqa: E731
        print(f"{name:<32}{fmt(m):>18}{fmt(t) if t is not None else '':>18}")
    print("\nH1: leave-one-out share / Shapley share, by group")
    for group, row in r["h1"]["groups"].items():
        print(f"  {group:<20} Shapley {row['shapley_share']:.3f}  leave-one-out {row['loo_share']['mean']:.3f}"
              f"  ratio {row['ratio']['mean']:.2f} +/- {row['ratio']['ci']:.2f}")
    if "spearman_overlap_vs_gap" in r["h1"]:
        print(f"  rank correlation, overlap vs leave-one-out's over-credit: {r['h1']['spearman_overlap_vs_gap']:.2f}")
    print("\nH2: misallocated against leave-one-out / against Shapley")
    for name, row in r["h2"].items():
        print(f"  {name:<20} {row['misallocated_vs_loo']:.3f} / {row['misallocated_vs_shapley']:.3f}")
    print(f"\nH3: leave-one-out {loo_err.mean():.3f} at {n + 1} models; Monte Carlo by budget:")
    for b, m, h in zip(budgets, r["h3"]["monte_carlo"]["mean"], r["h3"]["monte_carlo"]["ci"]):
        print(f"  {b:>6} models  {m:.3f} +/- {h:.3f}")
    print(f"  smallest budget where Monte Carlo beats leave-one-out on average: {r['h3']['smallest_budget_beating_loo']}")
    for name, row in r["pooling"].items():
        print(f"\nPooling {name}: split {row['split']['mean']:.3f}, pooled {row['pooled']['mean']:.3f}, "
              f"difference {row['pooled_minus_split']['mean']:.3f} +/- {row['pooled_minus_split']['ci']:.3f}")


if __name__ == "__main__":
    main()
