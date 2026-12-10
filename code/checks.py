"""Checks that the study's negative result is not a measurement artefact. Writes run/checks.json.

    python checks.py data.pt run

1. Author recovery. Each output continues a prompt from one author's held-out text (outputs are grouped by
   author, k / n per author, as coalitions.py makes them). If the model has learned author style, exact
   Shapley credit for an output should go mostly to the prompt's author. Reports, for exact Shapley (seed-
   averaged and one seed) and every method, how often the prompt's author gets the most credit (chance is
   1 / n) and the prompt author's mean share of the output's credit.
2. Per-output misallocation. Revenue shares sum credit over all outputs, which can hide per-output errors:
   an equal split can look fine in total while being wrong on every output. Here the misallocated fraction
   is computed per output (shares of that output's credit) and averaged over outputs whose Shapley credit
   has a positive part.
3. Held-out text as the utility. The same comparison with the ground truth and the retraining methods
   computed on real held-out text (one "output" per author) instead of generated outputs.

Retraining methods (leave-one-out, exact Shapley) are run on one seed's table at a time and averaged over
seeds with a 95% t-interval, as in hypotheses.py; single-model methods are read from run/methods.pt.
"""
import json
import sys
from pathlib import Path

import torch

from credit import leave_one_out, mean_ci, misallocated, pay_by_volume, shapley


def ci(values):
    mean, half = mean_ci(torch.as_tensor(values, dtype=torch.float64))
    return {"mean": mean.tolist(), "ci": half.tolist()}


def column_shares(c):
    """Each output's shares of its own credit (negative credit paid 0); NaN where nothing is positive."""
    pos = c.clamp(min=0)
    total = pos.sum(0, keepdim=True)
    return torch.where(total > 0, pos / total.clamp(min=1e-300), torch.full_like(pos, float("nan")))


def per_output_misallocated(c, truth):
    a, b = column_shares(c), column_shares(truth)
    keep = ~torch.isnan(b[0])
    a = torch.where(torch.isnan(a), torch.full_like(a, 1.0 / len(a)), a)  # nothing positive: pay equally
    return float(0.5 * (a[:, keep] - b[:, keep]).abs().sum(0).mean())


def recovery(c, owner):
    """Fraction of outputs whose top-credited author is the prompt's author, and that author's mean share."""
    is_max = c == c.max(0, keepdim=True).values
    top = (is_max[owner, torch.arange(c.shape[1])] / is_max.sum(0)).mean()  # ties share the hit
    s = column_shares(c)
    own = s[owner, torch.arange(c.shape[1])]
    own = own[~torch.isnan(own)]
    return float(top), float(own.mean()) if len(own) else float("nan")


def compare(seeds, methods, owner):
    """Recovery and per-output misallocation for every method against exact Shapley on the seed mean."""
    truth = shapley(seeds.mean(0))
    out = {"shapley (seed-averaged)": dict(zip(("top_is_prompt_author", "prompt_author_share"),
                                               recovery(truth, owner)))}
    per_seed = {"exact Shapley, one seed": [shapley(s) for s in seeds],
                "leave-one-out": [leave_one_out(s) for s in seeds]}
    for name, cs in per_seed.items():
        rec = [recovery(c, owner) for c in cs]
        out[name] = {"top_is_prompt_author": ci([r[0] for r in rec]),
                     "prompt_author_share": ci([r[1] for r in rec]),
                     "per_output_misallocated": ci([per_output_misallocated(c, truth) for c in cs]),
                     "revenue_misallocated": ci([float(misallocated(c.sum(1), truth.sum(1))) for c in cs])}
    for name, c in methods.items():
        top, own = recovery(c, owner)
        out[name] = {"top_is_prompt_author": top, "prompt_author_share": own,
                     "per_output_misallocated": per_output_misallocated(c, truth),
                     "revenue_misallocated": float(misallocated(c.sum(1), truth.sum(1)))}
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    data = torch.load(sys.argv[1])
    run = Path(sys.argv[2])
    saved = torch.load(run / "utility.pt")
    seeds, names = saved["utility"].double(), saved["authors"]
    n, k = len(names), seeds.shape[2]
    owner = torch.arange(k) // (k // n)
    sizes = [len(data["train"][a]) for a in names]
    methods = {"pay-by-volume": pay_by_volume(sizes)[:, None].expand(n, k).double(),
               "equal split": torch.ones(n, k, dtype=torch.float64)}
    if (run / "methods.pt").exists():
        for name, c in torch.load(run / "methods.pt").items():
            if name in ("text similarity", "influence functions", "LoGra"):
                methods[name] = c.double()
    methods["leave-one-out (seed-averaged)"] = leave_one_out(seeds.mean(0))
    r = {"authors": names, "chance": 1 / n, "outputs": compare(seeds, methods, owner)}
    if "held_out" in saved:
        held = saved["held_out"].double()  # (seeds, coalitions, authors): one held-out text per author
        held_methods = {m: methods[m][:, :1].expand(n, n) for m in ("pay-by-volume", "equal split")}
        held_methods["leave-one-out (seed-averaged)"] = leave_one_out(held.mean(0))
        r["held_out_text"] = compare(held, held_methods, torch.arange(n))

    (run / "checks.json").write_text(json.dumps(r, indent=1))
    fmt = lambda v: f"{v['mean']:.3f} +/- {v['ci']:.3f}" if isinstance(v, dict) else f"{v:.3f}"  # noqa: E731
    for part, rows in [(p, r[p]) for p in ("outputs", "held_out_text") if p in r]:
        print(f"\n{part}: {n} authors, chance of naming the prompt's author {1 / n:.3f}")
        print(f"{'method':<32}{'top = prompt author':>22}{'prompt author share':>22}"
              f"{'per-output misalloc':>22}{'revenue misalloc':>20}")
        for name, row in rows.items():
            cells = [fmt(row[c]) if c in row else "" for c in
                     ("top_is_prompt_author", "prompt_author_share", "per_output_misallocated",
                      "revenue_misallocated")]
            print(f"{name:<32}{cells[0]:>22}{cells[1]:>22}{cells[2]:>22}{cells[3]:>20}")
    print(f"\nwrote {run / 'checks.json'}")


if __name__ == "__main__":
    main()
