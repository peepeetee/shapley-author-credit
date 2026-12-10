"""Averaged leave-one-out scored exactly over every k-subset of the fresh LOO runs (Nov 26, 2026).

loo_runs.py scored 500 random k-subsets per k, which left sampling error of up to about a point in the
report's numbers (46.6% at 1 run was really 45.4%). This enumerates all subsets instead.

    python loo_exact_nov26.py run12x/loo_runs.pt run12x/results_held_trak_total.json

Inputs: loo_runs.pt from results-nov18.zip, shape (runs, 1 + authors, texts): row 0 is the all-author model and
row 1 + i the model without author i. The truth is "shapley_share_pooled_seeds" in the results file (exact
Shapley on the utility averaged over the 11 runs, credit summed over texts, negatives paid nothing).
Needs numpy and torch (only to read the .pt file). Feasible up to about 22 runs.
"""
import itertools
import json
import sys

import numpy as np
import torch

tables = torch.load(sys.argv[1]).double().numpy()
truth = np.array(json.load(open(sys.argv[2]))["shapley_share_pooled_seeds"])
total = (tables[:, :1] - tables[:, 1:]).sum(-1)  # (runs, authors): LOO credit summed over texts
runs, n = total.shape
equal = 0.5 * np.abs(1 / n - truth).sum()


def misallocated(credit):
    paid = np.clip(credit, 0, None)
    s = paid.sum(-1, keepdims=True)
    share = np.where(s > 0, paid / np.where(s > 0, s, 1), 1 / n)  # no positive credit: equal split, as credit.py
    return 0.5 * np.abs(share - truth).sum(-1)


print(f"{runs} fresh runs, truth from the results file; equal split {equal:.4f}")
print(f"{'k':>3}{'models':>8}{'subsets':>9}{'mean':>8}{'2.5%':>8}{'97.5%':>8}{'min':>8}{'max':>8}{'beats equal':>13}")
for k in range(1, runs + 1):
    combos = np.array(list(itertools.combinations(range(runs), k)))
    pick = np.zeros((len(combos), runs))
    np.put_along_axis(pick, combos, 1, axis=1)
    e = misallocated(pick @ total / k)
    print(f"{k:>3}{(n + 1) * k:>8}{len(combos):>9}{e.mean():>8.4f}{np.quantile(e, .025):>8.3f}{np.quantile(e, .975):>8.3f}"
          f"{e.min():>8.3f}{e.max():>8.3f}{(e < equal).mean():>13.0%}")
