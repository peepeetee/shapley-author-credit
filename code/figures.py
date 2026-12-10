"""The report's figures, drawn from the results.json that hypotheses.py writes. Needs matplotlib.

    python figures.py run/results.json figures/     # writes shares, methods, effort and overlap as PDF and PNG
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, light mode
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("blue-gray-red", ["#2a78d6", "#f0efec", "#e34948"])

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def mean(v):
    return v["mean"] if isinstance(v, dict) else v


def err(v):
    return v["ci"] if isinstance(v, dict) else 0


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def shares_figure(r, out):
    names = r["authors"]
    series = [("Exact Shapley (truth)", r["shapley_share"]["mean"], r["shapley_share"]["ci"]),
              ("Leave-one-out (one seed)", r["methods"]["leave-one-out"]["shares"]["mean"],
               r["methods"]["leave-one-out"]["shares"]["ci"]),
              ("Pay-by-volume", r["methods"]["pay-by-volume"]["shares"], None)]
    if "LoGra" in r["methods"]:
        series.append(("LoGra", r["methods"]["LoGra"]["shares"], None))
    fig, ax = plt.subplots(figsize=(3.4, 0.28 * len(names) * len(series) / 3 + 0.9))
    height = 0.8 / len(series)
    for s, (label, values, ci) in enumerate(series):
        y = [i + (s - (len(series) - 1) / 2) * height for i in range(len(names))]
        ax.barh(y, values, height=height * 0.85, xerr=ci, color=SERIES[s], label=label,
                error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": INK2})
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Share of revenue")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    save(fig, out, "shares")


def methods_figure(r, out):
    label = {"leave-one-out": "leave-one-out, one run",
             "leave-one-out (seed-averaged)": f"leave-one-out, {r['seeds']} runs averaged",
             "exact Shapley, one seed": "exact Shapley, one run"}
    rows = [(label.get(name, name), row["misallocated"]) for name, row in r["methods"].items()]
    rows.sort(key=lambda t: mean(t[1]))
    fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(rows) + 0.6))
    ax.barh(range(len(rows)), [mean(v) for _, v in rows], xerr=[err(v) for _, v in rows], height=0.6,
            color=SERIES[0], error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": INK2})
    for i, (_, v) in enumerate(rows):
        ax.text(mean(v) + err(v) + 0.01, i, f"{mean(v):.2f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Misallocated fraction of revenue (0 = same as Shapley)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "methods")


def effort_figure(r, out):
    h = r["h3"]
    budgets, m, ci = h["budgets"], h["monte_carlo"]["mean"], h["monte_carlo"]["ci"]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.fill_between(budgets, [a - b for a, b in zip(m, ci)], [a + b for a, b in zip(m, ci)],
                    color=SERIES[0], alpha=0.18, linewidth=0)
    ax.plot(budgets, m, color=SERIES[0], linewidth=2, marker="o", markersize=4, label="Monte Carlo Shapley")
    ax.errorbar([h["leave_one_out_models"]], [h["leave_one_out"]["mean"]], yerr=[h["leave_one_out"]["ci"]],
                color=SERIES[1], marker="s", markersize=5, linewidth=0, elinewidth=1, capsize=2,
                label="Leave-one-out, one run")
    if "leave-one-out (seed-averaged)" in r["methods"]:  # leave-one-out on utilities averaged over 6 runs
        runs = r["seeds"] * h["leave_one_out_models"]
        ax.plot([runs], [r["methods"]["leave-one-out (seed-averaged)"]["misallocated"]], color=SERIES[2],
                marker="D", markersize=5, linewidth=0, label=f"Leave-one-out, {r['seeds']} runs averaged")
    ax.set_xscale("log")
    ticks = sorted({h["leave_one_out_models"]} | set(budgets[::2]) | {budgets[-1]})
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Retrained models (log scale)")
    ax.set_ylabel("Misallocated fraction")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    save(fig, out, "effort")


def overlap_figure(r, out):
    if "overlap_matrix" not in r:
        return
    names, mat = r["authors"], r["overlap_matrix"]
    limit = max(abs(v) for row in mat for v in row)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    image = ax.imshow(mat, cmap=DIVERGING, vmin=-limit, vmax=limit)
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color=INK)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Held-out text of")
    ax.set_ylabel("Fine-tuned on")
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Log-likelihood gain per character")
    save(fig, out, "overlap")


def shares_wide_figure(r, out):
    """Every author's revenue share under Shapley, one-run leave-one-out, pay-by-volume and LoGra, one row."""
    names = r["authors"]
    series = [("Exact Shapley (truth)", r["shapley_share"]["mean"], r["shapley_share"]["ci"]),
              ("Leave-one-out, one run", r["methods"]["leave-one-out"]["shares"]["mean"],
               r["methods"]["leave-one-out"]["shares"]["ci"]),
              ("Pay-by-volume", r["methods"]["pay-by-volume"]["shares"], None)]
    if "LoGra" in r["methods"]:
        series.append(("LoGra", r["methods"]["LoGra"]["shares"], None))
    fig, ax = plt.subplots(figsize=(6.7, 1.7))
    width = 0.8 / len(series)
    for s, (label, values, ci) in enumerate(series):
        x = [i + (s - (len(series) - 1) / 2) * width for i in range(len(names))]
        ax.bar(x, values, width=width * 0.9, yerr=ci, color=SERIES[s], label=label,
               error_kw={"elinewidth": 0.7, "capsize": 1.2, "ecolor": INK2})
    pretty = {"austen_a": "Austen A", "austen_b": "Austen B", "anne": "A. Brontë", "charlotte": "C. Brontë",
              "emily": "E. Brontë", "doyle_copy": "Doyle copy"}
    ax.set_xticks(range(len(names)), [pretty.get(n, n.capitalize()) for n in names], fontsize=7, rotation=20)
    ax.set_ylabel("Share of revenue")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(series), fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "shares_wide")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    r = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for draw in (shares_figure, shares_wide_figure, methods_figure, effort_figure, overlap_figure):
        draw(r, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
