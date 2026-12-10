"""Figures for the 3M main result, drawn from a summary.py text file (held-out section). Dec 9, 2026.

    python figures_3m.py mac-summary-4seeds.txt out_dir [label]

Writes effort.pdf/png (Monte Carlo Shapley and averaged LOO against retrained models, equal split, and one
seed's exact Shapley against the others when the file has it) and shares.pdf/png (exact Shapley, averaged LOO,
pay-by-volume per author). Same style as code/credit/figures.py. Reads only the "held-out text" section.
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})
NAMES = {"austen": "Austen", "dickens": "Dickens", "trollope": "Trollope", "eliot": "Eliot", "anne": "A. Brontë",
         "charlotte": "C. Brontë", "emily": "E. Brontë", "shakespeare": "Shakespeare", "whitman": "Whitman",
         "twain": "Twain", "doyle": "Doyle"}
ORDER = ["austen", "dickens", "trollope", "eliot", "anne", "charlotte", "emily", "shakespeare", "whitman", "twain", "doyle"]


def held_section(text):
    start = text.index("=== held-out text")
    end = text.find("\n=== ", start + 5)
    return text[start:end if end > 0 else None]


def share_line(sec, label):
    m = re.search(rf"^{re.escape(label)}\s+(.*)$", sec, re.M)
    return {k: float(v) for k, v in re.findall(r"([a-z]+) ([0-9.]+)", m.group(1))}


def parse(path):
    sec = held_section(Path(path).read_text(encoding="utf-8", errors="replace"))
    r = {"shapley": share_line(sec, "exact Shapley shares:"), "loo": share_line(sec, "leave-one-out shares:"),
         "volume": share_line(sec, "pay-by-volume shares:")}
    r["equal"] = float(re.search(r"^\s+equal split\s+([0-9.]+)", sec, re.M).group(1))
    r["loo_curve"] = []
    for k, mean, rest in re.findall(r"leave-one-out,\s+(\d+) fresh runs\s+([0-9.]+)\s+\((.*)\)", sec):
        lo_hi = re.search(r"([0-9.]+) to ([0-9.]+)", rest)
        models = int(re.search(r"(\d+) models", rest).group(1))
        r["loo_curve"].append((models, float(mean), float(lo_hi.group(1)), float(lo_hi.group(2))))
    r["mc"] = [(int(b), float(v)) for b, v in re.findall(r"Monte Carlo Shapley,\s+(\d+) models\s+([0-9.]+)", sec)]
    ex = re.search(r"exact Shapley, one seed\s+([0-9.]+)", sec)
    r["exact_one"] = float(ex.group(1)) if ex else None
    r["mc_graded_on_same_seed"] = "THE SAME SEED" in sec.split("misallocated revenue")[0]
    return r


def effort(r, out, players):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    first = min([b for b, _ in r["mc"]] + [p[0] for p in r["loo_curve"]])
    ax.axhline(r["equal"], color=INK2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.text(first, r["equal"] - 0.012, "equal split", ha="left", va="top", fontsize=7, color=INK2)
    ax.plot([b for b, _ in r["mc"]], [v for _, v in r["mc"]], color=SERIES[0], linewidth=2, marker="o",
            markersize=4, label="Monte Carlo Shapley")
    c = r["loo_curve"]
    ax.fill_between([p[0] for p in c], [p[2] for p in c], [p[3] for p in c], color=SERIES[1], alpha=0.15, linewidth=0)
    ax.plot([p[0] for p in c], [p[1] for p in c], color=SERIES[1], linewidth=2, marker="s", markersize=3.5,
            label="Leave-one-out, runs averaged")
    full = 2 ** players - 1
    if r["exact_one"] is not None:
        ax.plot([full], [r["exact_one"]], color=INK, marker="D", markersize=4.5, linestyle="none", zorder=5,
                label="Exact Shapley, one run")
    ax.set_xscale("log")
    ticks = [t for t in [12, 48, 120, 240, 600, 2047] if t <= full]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Retrained models (log scale)")
    ax.set_ylabel("Misallocated fraction")
    ax.set_ylim(0, 0.6)
    ax.legend(fontsize=7, loc="upper right", borderaxespad=0.1, handlelength=1.8, labelspacing=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"effort.{ext}")
    plt.close(fig)


def shares(r, out):
    names = [n for n in ORDER if n in r["shapley"]]
    fig, ax = plt.subplots(figsize=(6.7, 1.9))
    w = 0.26
    for i, (key, label, col) in enumerate([("shapley", "Exact Shapley (truth)", INK), ("loo", "Leave-one-out, runs averaged", SERIES[1]),
                                            ("volume", "Pay-by-volume", SERIES[2])]):
        ax.bar([j + (i - 1) * w for j in range(len(names))], [r[key][n] for n in names], w, color=col, label=label)
    ax.set_xticks(range(len(names)), [NAMES[n] for n in names], fontsize=7, rotation=20, ha="right")
    ax.set_ylabel("Share of revenue")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"shares.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    r = parse(sys.argv[1])
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    effort(r, out, len(r["shapley"]))
    shares(r, out)
    print("equal", r["equal"], "| LOO curve", r["loo_curve"][-1], "| MC", r["mc"][-1], "| exact one", r["exact_one"],
          "| MC graded on same seed:", r["mc_graded_on_same_seed"])
    print("written", out)
