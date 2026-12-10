"""Analyse fresh leave-one-out runs against an exact-Shapley truth (Nov 26, 2026).

    python analyse_loo_nov26.py <loo_runs.pt> <truth_nov26.json> <run name> [--groups run12x|run8|dup]

loo_runs.pt: (runs, 1 + authors, texts), row 0 the all-author model, row 1 + i the model without author i.
truth_nov26.json: {run: {"authors": [...], "truth_credit_author_by_text": [[...]]}} from dump_truth_nov26.py.
Prints, for the main netting rule (credit summed over texts, negative totals paid nothing) and for per-text netting:
averaged LOO's misallocated fraction by number of runs, its shares from all runs with bootstrap intervals,
group credit ratios, and each author's mean LOO credit in standard errors.
"""
import json
import sys

import numpy as np
import torch

GROUPS = {
    "run12x": {"Austen halves": ["austen_a", "austen_b"], "Victorian": ["dickens", "trollope", "eliot"],
               "Brontes": ["anne", "charlotte", "emily"], "distinct": ["shakespeare", "whitman", "twain", "doyle"]},
    "run8": {"Austen halves": ["austen_a", "austen_b"], "Victorian": ["dickens", "trollope"],
             "distinct": ["shakespeare", "whitman", "twain", "doyle"]},
    "dup": {"Doyle pair": ["doyle", "doyle_copy"], "Victorian": ["dickens", "trollope"],
            "other distinct": ["shakespeare", "whitman", "twain"]},
}


def shares_total(credit):  # credit (..., authors, texts) -> shares (..., authors)
    paid = np.clip(credit.sum(-1), 0, None)
    s = paid.sum(-1, keepdims=True)
    return np.where(s > 0, paid / np.where(s > 0, s, 1), 1 / credit.shape[-2])


def shares_per_text(credit):  # clip per text, each text pays equal revenue
    paid = np.clip(credit, 0, None)
    s = paid.sum(-2, keepdims=True)
    per = np.where(s > 0, paid / np.where(s > 0, s, 1), 1 / credit.shape[-2])
    return per.mean(-1)


def main():
    tables = torch.load(sys.argv[1]).double().numpy()
    info = json.load(open(sys.argv[2]))[sys.argv[3]]
    names = info["authors"]
    truth_credit = np.array(info["truth_credit_author_by_text"])
    groups = GROUPS[sys.argv[5]] if len(sys.argv) > 5 else GROUPS["run12x"]
    loo = tables[:, :1] - tables[:, 1:]  # (runs, authors, texts)
    runs, n, texts = loo.shape
    rng = np.random.default_rng(0)
    print(f"{sys.argv[3]}: {runs} fresh LOO runs, {n} players, {texts} texts, truth from {info['runs']} runs")
    for label, shares in (("total netting", shares_total), ("per-text netting", shares_per_text)):
        truth = shares(truth_credit)
        mis = lambda c: 0.5 * np.abs(shares(c) - truth).sum(-1)
        equal = 0.5 * np.abs(1 / n - truth).sum()
        print(f"\n== {label}: equal split {equal:.4f}")
        print(f"{'k':>4}{'models':>8}{'mean':>8}{'2.5%':>8}{'97.5%':>8}{'beats equal':>13}")
        ks = [k for k in (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 15, 20, 30, 40, 50, 75, 100, 150, 200) if k <= runs]
        curve = {}
        for k in ks:
            if k == runs:
                e = np.array([mis(loo.mean(0))])
            else:
                m = 20000
                idx = np.argsort(rng.random((m, runs)), axis=1)[:, :k]
                e = np.concatenate([mis(loo[idx[i:i + 2000]].mean(1)) for i in range(0, m, 2000)])
            curve[k] = (float(e.mean()), float(np.quantile(e, .025)), float(np.quantile(e, .975)))
            print(f"{k:>4}{(n + 1) * k:>8}{e.mean():>8.4f}{np.quantile(e, .025):>8.3f}{np.quantile(e, .975):>8.3f}{(e < equal).mean():>13.0%}")
        # all runs averaged, with a bootstrap over runs
        full = shares(loo.mean(0))
        boot_idx = rng.integers(0, runs, (5000, runs))
        boot = np.concatenate([shares(loo[boot_idx[i:i + 500]].mean(1)) for i in range(0, 5000, 500)])
        bm = 0.5 * np.abs(boot - truth).sum(-1)
        print(f"all {runs} runs averaged: misallocated {mis(loo.mean(0)):.4f}; bootstrap 95% {np.quantile(bm, .025):.3f}-{np.quantile(bm, .975):.3f},"
              f" below equal split in {(bm < equal).mean():.0%} of resamples")
        top = (loo.mean(0).argmax(0) == np.arange(texts)[: n].clip(max=n - 1)) if texts == n else None
        if top is not None:
            print(f"names the text's own author top for {int(top.sum())} of {texts} texts")
        print(f"{'author':<12}{'truth':>8}{'LOO':>8}{'95% lo':>8}{'95% hi':>8}{'ratio':>8}")
        for i, a in enumerate(names):
            lo, hi = np.quantile(boot[:, i], [.025, .975])
            ratio = full[i] / truth[i] if truth[i] > 0 else float('nan')
            print(f"{a:<12}{truth[i]:>8.3f}{full[i]:>8.3f}{lo:>8.3f}{hi:>8.3f}{ratio:>8.2f}")
        print("group ratios (LOO share / Shapley share), bootstrap 95%:")
        for g, members in groups.items():
            ix = [names.index(a) for a in members if a in names]
            if not ix or truth[ix].sum() == 0:
                continue
            r = boot[:, ix].sum(1) / truth[ix].sum()
            print(f"  {g:<16} Shapley {truth[ix].sum():.3f}  LOO {full[ix].sum():.3f}  ratio {full[ix].sum() / truth[ix].sum():.2f}"
                  f"  ({np.quantile(r, .025):.2f}-{np.quantile(r, .975):.2f})")
        if label == "total netting":
            tot = loo.sum(-1)
            z = tot.mean(0) / (tot.std(0, ddof=1) / np.sqrt(runs))
            print("mean LOO credit in standard errors: " + ", ".join(f"{a} {v:+.1f}" for a, v in zip(names, z)))
            json.dump({"curve": curve, "equal": float(equal), "players": n},
                      open(f"loo_curve_{sys.argv[3]}.json", "w"))


if __name__ == "__main__":
    main()
