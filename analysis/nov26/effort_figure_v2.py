"""Figure 1 (right) with the averaged leave-one-out curve at matched budgets (Nov 26, 2026).

    python effort_figure_v2.py results_held_trak_total.json loo_curve.json out_dir [max_k]

loo_curve.json: {"curve": {k: [mean, lo, hi] or mean}, "equal": x, "players": n} from analyse_loo_nov26.py or a
CURVE_JSON line of loo_analysis_nov26.py,
or the older {k: {"models":..,"mean":..,"lo":..,"hi":..}, "equal": x} from the exact 20-run script.
Same style as figures.py.
"""
import json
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

r = json.loads(Path(sys.argv[1]).read_text())
c = json.loads(Path(sys.argv[2]).read_text())
out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
max_k = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
h = r["h3"]
per_run = h["leave_one_out_models"]
if "curve" in c:
    as3 = lambda v: (v[0], v[1], v[2]) if isinstance(v, list) else (v, v, v)  # CURVE_JSON gives the mean only
    pts = sorted((int(k), *as3(v)) for k, v in c["curve"].items() if int(k) <= max_k)
else:
    pts = sorted((int(k), v["mean"], v["lo"], v["hi"]) for k, v in c.items() if k != "equal" and int(k) <= max_k)
equal = c["equal"]
budgets, m, ci = h["budgets"], h["monte_carlo"]["mean"], h["monte_carlo"]["ci"]

fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.axhline(equal, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
ax.text(budgets[0], equal - 0.012, "equal split", ha="left", va="top", fontsize=7, color=INK2)
ax.fill_between(budgets, [a - b for a, b in zip(m, ci)], [a + b for a, b in zip(m, ci)],
                color=SERIES[0], alpha=0.18, linewidth=0)
ax.plot(budgets, m, color=SERIES[0], linewidth=2, marker="o", markersize=4, label="Monte Carlo Shapley")
x = [per_run * k for k, *_ in pts]
ax.plot(x, [p[1] for p in pts], color=SERIES[1], linewidth=2, marker="s", markersize=3.5,
        label="Leave-one-out, runs averaged")
exact = r["methods"]["exact Shapley, one seed"]["misallocated"]  # one run's exact values against the truth
full = 2 ** len(r["authors"]) - 1
ax.errorbar([full], [exact["mean"]], yerr=[exact["ci"]], color=INK, marker="D", markersize=4.5, linestyle="none",
            elinewidth=0.9, capsize=1.5, zorder=5, label="Exact Shapley, one run")
ax.set_xscale("log")
ticks = [13, 39, 156, 520, 1300, 4095]
ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
ax.minorticks_off()
ax.set_xlabel("Retrained models (log scale)")
ax.set_ylabel("Misallocated fraction")
ax.set_ylim(0, 0.55)
ax.legend(fontsize=7, loc="upper right", borderaxespad=0.1, handlelength=1.8, labelspacing=0.3)
for ext in ("pdf", "png"):
    fig.savefig(out / f"effort.{ext}")
print("written", out / "effort.pdf")
