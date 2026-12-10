"""Every crediting method on real held-out text instead of generated outputs. Writes run/methods_held.pt.

    python heldout.py data.pt run

Generated outputs turned out to carry almost no author signal (checks.py: exact Shapley names the prompt's
author for 11% of outputs with 12 authors, chance 8%), while held-out text carries a strong one (100%). So
the comparison is repeated with the utility coalitions.py already records for held-out text: the mean
log-likelihood gain per character on 32 fixed windows of each author's held-out text. Each author's
held-out text is one "output". The methods that need no retraining are computed on the same windows
(held_out_windows), with every position scored, as score_by_author does, and averaged per author.
Then: python hypotheses.py data.pt run --held   (and figures.py on run/results_held.json).
"""
import sys
from pathlib import Path

import torch

from coalitions import held_out_windows
from influence import author_influence
from logra import author_logra
from model import CTX, BatchedTinyGPT
from similarity import similarity_credit


def per_author(credit, owner, n):
    """(authors, windows) credit averaged over each held-out author's windows: (authors, held-out authors)."""
    return torch.stack([credit[:, owner == b].mean(1) for b in range(n)], 1).double().cpu()


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    data = torch.load(sys.argv[1])
    run = Path(sys.argv[2])
    names = torch.load(run / "utility.pt")["authors"]
    n = len(names)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    held, owner = held_out_windows(data, names, "cpu")
    methods = {"text similarity": per_author(similarity_credit([data["train"][a] for a in names], held), owner, n)}
    full = BatchedTinyGPT(1)
    full.load_state_dict(torch.load(run / "full.pt", map_location="cpu"))
    full = full.to(device)
    g = torch.Generator().manual_seed(0)  # training windows drawn as in analyse.py
    sizes = [len(data["train"][a]) for a in names]
    windows = []
    for a, size in zip(names, sizes):
        starts = torch.randint(size - CTX - 1, (max(8, round(256 * size / sum(sizes))),), generator=g)
        windows.append(data["train"][a].long()[starts[:, None] + torch.arange(CTX + 1)].to(device))
    held = held.to(device)
    methods["influence functions"] = per_author(author_influence(full, windows, held, prompt=1), owner, n)
    methods["LoGra"] = per_author(author_logra(full, windows, held, 1), owner, n)
    torch.save(methods, run / "methods_held.pt")
    for name, c in methods.items():
        print(f"{name:<20} diagonal share of each held-out author's positive credit: "
              + " ".join(f"{float(c[b, b].clamp(min=0) / c[:, b].clamp(min=0).sum().clamp(min=1e-300)):.2f}"
                         for b in range(n)))
    print(f"wrote {run / 'methods_held.pt'}")


if __name__ == "__main__":
    main()
