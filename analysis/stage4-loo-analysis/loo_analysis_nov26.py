"""Analyse fresh leave-one-out (LOO) runs against the exact-Shapley truth. Needs only PyTorch. Nov 26, 2026.

    python loo_analysis_nov26.py truth_nov26.json run12x:run12x rundup:dup run8b:run8 run8c:run8

Each argument is <folder>:<group set>. Reads <folder>/loo_runs.pt, shape (runs, 1 + players, texts): row 0 is the
all-player model and row 1 + i the model without player i. The truth is truth_nov26.json's per-text exact Shapley
credit. Two netting rules: "total" (credit summed over texts, negative totals paid nothing) and "per-text" (negative
credit clipped per text, each text pays equal revenue). Changes no files.
"""
import json
import sys

import torch

torch.set_default_dtype(torch.float64)
GROUPS = {
    "run12x": {"Austen halves": ["austen_a", "austen_b"], "Victorian": ["dickens", "trollope", "eliot"],
               "Brontes": ["anne", "charlotte", "emily"], "distinct": ["shakespeare", "whitman", "twain", "doyle"]},
    "run8": {"Austen halves": ["austen_a", "austen_b"], "Victorian": ["dickens", "trollope"],
             "distinct": ["shakespeare", "whitman", "twain", "doyle"]},
    "dup": {"Doyle pair": ["doyle", "doyle_copy"], "Victorian": ["dickens", "trollope"],
            "other distinct": ["shakespeare", "whitman", "twain"]},
}
KS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 50, 75, 100, 150, 200)


def norm(paid, dim):
    s = paid.sum(dim, keepdim=True)
    return torch.where(s > 0, paid / s.clamp(min=1e-300), torch.full_like(paid, 1 / paid.shape[dim]))


def shares_total(c):  # c (..., players, texts) -> (..., players)
    return norm(c.sum(-1).clamp(min=0), -1)


def shares_per_text(c):
    return norm(c.clamp(min=0), -2).mean(-1)


def q(x, p):
    return float(torch.quantile(x, p))


def analyse(folder, group_set, info, g):
    names = list(info["authors"])
    truth_credit = torch.tensor(info["truth_credit_author_by_text"])
    tables = torch.load(f"{folder}/loo_runs.pt", map_location="cpu").double()
    loo = tables[:, :1] - tables[:, 1:]  # (runs, players, texts)
    runs, n, texts = loo.shape
    flat = loo.reshape(runs, n * texts)
    back = lambda m: m.reshape(-1, n, texts)
    print(f"\n######## {folder}: {runs} fresh LOO runs, {n} players, {texts} texts, truth from {info['runs']} runs")
    for label, shares in (("total", shares_total), ("per-text", shares_per_text)):
        truth = shares(truth_credit)
        mis = lambda m: 0.5 * (shares(back(m)) - truth).abs().sum(-1)
        equal = float(0.5 * (1 / n - truth).abs().sum())
        print(f"\n== {folder}, {label} netting: equal split {equal:.4f}")
        print(f"{'k':>4}{'models':>8}{'mean':>8}{'2.5%':>8}{'97.5%':>8}{'beats equal':>13}")
        curve = {}
        for k in [k for k in KS if k <= runs]:
            if k == runs:
                e = mis(flat.mean(0, keepdim=True))
            else:  # 4000 random k-subsets, without replacement
                pick = torch.zeros(4000, runs)
                pick.scatter_(1, torch.rand(4000, runs, generator=g).argsort(1)[:, :k], 1.0)
                e = mis(pick @ flat / k)
            curve[k] = round(float(e.mean()), 4)
            print(f"{k:>4}{(n + 1) * k:>8}{e.mean():>8.4f}{q(e, .025):>8.3f}{q(e, .975):>8.3f}{float((e < equal).double().mean()):>13.0%}")
        print("CURVE_JSON " + json.dumps({"run": folder, "netting": label, "equal": round(equal, 4), "players": n, "curve": curve}))
        # all runs averaged, with a bootstrap over runs (with replacement)
        full = shares(back(flat.mean(0, keepdim=True)))[0]
        counts = torch.zeros(5000, runs)
        counts.scatter_add_(1, torch.randint(0, runs, (5000, runs), generator=g), torch.ones(5000, runs))
        boot = shares(back(counts @ flat / runs))
        bm = 0.5 * (boot - truth).abs().sum(-1)
        print(f"all {runs} runs averaged: misallocated {float(mis(flat.mean(0, keepdim=True))):.4f}; bootstrap 95% {q(bm, .025):.3f} to {q(bm, .975):.3f};"
              f" below the equal split in {float((bm < equal).double().mean()):.0%} of resamples")
        half = runs // 2
        order = torch.rand(1000, runs, generator=g).argsort(1)
        a = torch.zeros(1000, runs).scatter_(1, order[:, :half], 1.0)
        b = torch.zeros(1000, runs).scatter_(1, order[:, half:2 * half], 1.0)
        d = 0.5 * (shares(back(a @ flat / half)) - shares(back(b @ flat / half))).abs().sum(-1)
        print(f"two disjoint halves of {half} runs each differ by {float(d.mean()):.4f} (95% {q(d, .025):.3f} to {q(d, .975):.3f})")
        if texts == n:
            top = back(flat.mean(0, keepdim=True))[0].argmax(0) == torch.arange(n)
            print(f"all-run LOO gives a text's own player the most credit for {int(top.sum())} of {n} texts"
                  f" (truth: {int((truth_credit.argmax(0) == torch.arange(n)).sum())})")
        print(f"{'player':<12}{'truth':>8}{'LOO':>8}{'95% lo':>8}{'95% hi':>8}{'ratio':>8}")
        for i, name in enumerate(names):
            ratio = f"{float(full[i] / truth[i]):.2f}" if truth[i] > 0 else "-"
            print(f"{name:<12}{float(truth[i]):>8.3f}{float(full[i]):>8.3f}{q(boot[:, i], .025):>8.3f}{q(boot[:, i], .975):>8.3f}{ratio:>8}")
        print("group ratios (LOO share / Shapley share), bootstrap 95%:")
        for gname, members in GROUPS[group_set].items():
            ix = [names.index(m) for m in members if m in names]
            if not ix or float(truth[ix].sum()) == 0:
                continue
            r = boot[:, ix].sum(1) / truth[ix].sum()
            print(f"  {gname:<16} Shapley {float(truth[ix].sum()):.3f}  LOO {float(full[ix].sum()):.3f}"
                  f"  ratio {float(full[ix].sum() / truth[ix].sum()):.2f}  ({q(r, .025):.2f} to {q(r, .975):.2f})")
        if label == "total":
            tot = loo.sum(-1)
            z = tot.mean(0) / (tot.std(0) / runs ** 0.5)
            print("mean LOO credit in standard errors: " + ", ".join(f"{a} {float(v):+.1f}" for a, v in zip(names, z)))


def main():
    info = json.load(open(sys.argv[1]))
    g = torch.Generator().manual_seed(0)
    for arg in sys.argv[2:]:
        folder, group_set = arg.split(":")
        try:
            analyse(folder, group_set, info[folder], g)
        except Exception as e:  # keep going so one bad folder does not hide the others
            print(f"\n######## {folder}: FAILED: {e!r}")


if __name__ == "__main__":
    main()
