"""The headline numbers of a rerun.py run folder, for held-out text and for each set of generated outputs.

    python summary.py data11.pt runs/NAME            # prints the tables and writes runs/NAME/summary.json

For each utility it prints
  - revenue shares: exact Shapley (the truth: all finished seeds averaged), leave-one-out averaged over all
    fresh runs (loo_rerun.py), and pay-by-volume;
  - the fraction of revenue misallocated, as in the report (credit summed over texts, negative totals paid 0):
    equal split, pay-by-volume, one seed's leave-one-out, leave-one-out averaged over k fresh runs (for k up to
    half the runs with the spread over subsets; for all the runs with a bootstrap interval, the runs redrawn with
    replacement), Monte Carlo Shapley by number of models, and how far apart two seeds' exact Shapley are;
  - how often the top-credited author of a text is the author it came from;
  - the credit each author gets on each author's texts, under exact Shapley and under averaged leave-one-out.
What each line is graded against. Equal split, pay-by-volume and the fresh leave-one-out runs share no training
run with any seed, so they are graded against exact Shapley on all finished seeds averaged. A method that is run
on one seed's table (that seed's leave-one-out, Monte Carlo) is graded against exact Shapley on the other seeds.
With one finished seed that is impossible: it is graded against its own seed, and the header says so.
"""
import argparse
import json
from pathlib import Path

import torch

from credit import leave_one_out, misallocated, monte_carlo_shapley, pay_by_volume, shapley, shares, total_credit

ORDERS = 400  # random orders per Monte Carlo replay; enough for every budget printed (see mc_curve)


def mc_curve(table, truth, budgets, repeats, generator):
    """Mean misallocation, and mean number of distinct models really used, at each budget of models."""
    error = torch.zeros(len(budgets), dtype=torch.float64)
    used = torch.zeros(len(budgets), dtype=torch.float64)
    for _ in range(repeats):
        estimates, cost = monte_carlo_shapley(table, ORDERS, generator)
        if cost[-1] <= budgets[-1]:
            raise SystemExit(f"{ORDERS} orders use only {cost[-1]} models, fewer than the budget of {budgets[-1]}")
        for b, budget in enumerate(budgets):
            fits = [t for t, c in enumerate(cost) if c <= budget]
            error[b] += float(misallocated(total_credit(estimates[fits[-1]]), truth)) if fits else float("nan")
            used[b] += cost[fits[-1]] if fits else float("nan")
    return (error / repeats).tolist(), (used / repeats).tolist()


def names_owner(credit, owner):
    """How often the text's own author has the most credit. credit: (authors, texts)."""
    return float((credit.argmax(0) == owner).double().mean())


def by_owner(credit, owner, n):
    """(authors, texts) -> (authors, authors): mean credit on the texts that came from each author."""
    return torch.stack([credit[:, owner == a].mean(1) for a in range(n)], 1)


def analyse(label, seeds, owner, loo_runs, sizes, names, subsets, repeats):
    """seeds: (seeds, coalitions, texts); owner: the author each text came from; loo_runs: (runs, 1 + n, texts)."""
    n, k = len(names), seeds.shape[2]
    full = (1 << n) - 1
    separate = len(seeds) > 1
    exact = shapley(seeds.mean(0))
    truth = total_credit(exact)
    volume = pay_by_volume(sizes)
    r = {"utility": label, "seeds": len(seeds), "texts": k, "truth_from_separate_runs": separate,
         "shapley_shares": shares(truth).tolist(), "volume_shares": shares(volume).tolist(),
         "equal_split": float(misallocated(torch.ones(n, dtype=torch.float64), truth)),
         "pay_by_volume": float(misallocated(volume, truth)),
         "shapley_names_author": names_owner(exact, owner),
         "shapley_credit_by_text_author": by_owner(exact, owner, n).tolist()}

    def others(s):  # the truth a method run on seed s is graded against
        keep = [i for i in range(len(seeds)) if i != s] if separate else [s]
        return total_credit(shapley(seeds[keep].mean(0)))

    r["exact_shapley_one_seed"] = [float(misallocated(total_credit(shapley(seeds[s])), others(s)))
                                   for s in range(len(seeds))] if separate else None
    r["loo_one_seed"] = [float(misallocated(total_credit(leave_one_out(seeds[s])), others(s))) for s in range(len(seeds))]
    r["loo_names_author"] = [names_owner(leave_one_out(seeds[s]), owner) for s in range(len(seeds))]
    budgets = sorted({m * (n + 1) for m in (1, 2, 4, 5, 8, 10, 12, 20, 40, 50) if m * (n + 1) < full})
    r["monte_carlo"] = {"budget": [], "models_used": [], "misallocated": []}
    if budgets:  # always, from 3 authors up
        curves = torch.tensor([mc_curve(seeds[s], others(s), budgets, repeats, torch.Generator().manual_seed(1000 + s))
                               for s in range(len(seeds))], dtype=torch.float64)  # (seeds, 2, budgets)
        r["monte_carlo"] = {"budget": budgets, "models_used": curves[:, 1].mean(0).tolist(),
                            "misallocated": curves[:, 0].mean(0).tolist()}
    if loo_runs is not None and len(loo_runs):
        loo = loo_runs[:, :1] - loo_runs[:, 1:]  # (runs, authors, texts)
        runs, average = len(loo), loo.mean(0)
        g, by_k = torch.Generator().manual_seed(0), {}
        for size in sorted({s for s in (1, 2, 5, 10, 20, 50, 100, 200) if s < runs}):
            errors = torch.tensor([float(misallocated(total_credit(loo[torch.randperm(runs, generator=g)[:size]].mean(0)), truth))
                                   for _ in range(subsets)], dtype=torch.float64)
            spread = 2 * size <= runs  # bigger subsets of the same runs overlap, so their spread would be too narrow
            by_k[size] = {"mean": float(errors.mean()),
                          "low": float(errors.quantile(0.025)) if spread else None,
                          "high": float(errors.quantile(0.975)) if spread else None,
                          "beats_equal_split": float((errors < r["equal_split"]).double().mean()) if spread else None}
        boot = torch.tensor([float(misallocated(total_credit(loo[torch.randint(runs, (runs,), generator=g)].mean(0)), truth))
                             for _ in range(1000 if runs > 1 else 0)], dtype=torch.float64)  # the runs, redrawn with replacement
        by_k[runs] = {"mean": float(misallocated(total_credit(average), truth)),
                      "low": float(boot.quantile(0.025)) if runs > 1 else None,
                      "high": float(boot.quantile(0.975)) if runs > 1 else None, "beats_equal_split": None}
        r["loo_fresh_runs"] = {"runs": runs, "models_per_run": n + 1, "by_runs_averaged": by_k,
                               "shares_all_runs": shares(total_credit(average)).tolist(),
                               "names_author_one_run": float(torch.tensor([names_owner(c, owner) for c in loo]).mean()),
                               "names_author_all_runs": names_owner(average, owner),
                               "credit_by_text_author": by_owner(average, owner, n).tolist()}
    return r


def matrix(title, rows, names):
    print(f"  {title}")
    print("  " + " " * 12 + "".join(f"{a[:9]:>10}" for a in names))
    for a, row in zip(names, rows):
        print(f"  {a:<12}" + "".join(f"{1000 * v:>+10.1f}" for v in row))


def show(r, names):
    fresh = r.get("loo_fresh_runs")
    how = "the other seed(s)" if r["truth_from_separate_runs"] else "THE SAME SEED (one seed: those lines are flattered)"
    print(f"\n=== {r['utility']}: {r['texts']} texts, {r['seeds']} finished seed(s)")
    print(f"    graded against exact Shapley on: all seeds averaged (equal split, pay-by-volume, fresh leave-one-out runs); "
          f"{how} (one seed's leave-one-out, Monte Carlo)")
    line = lambda values: "  ".join(f"{a} {s:.3f}" for a, s in zip(names, values))
    print("exact Shapley shares:   " + line(r["shapley_shares"]))
    if fresh:
        print(f"leave-one-out shares:   " + line(fresh["shares_all_runs"]) + f"   ({fresh['runs']} fresh runs averaged)")
    print("pay-by-volume shares:   " + line(r["volume_shares"]))
    print(f"top-credited author is the text's author (chance {1 / len(names):.3f}): exact Shapley {r['shapley_names_author']:.3f}, "
          f"one seed's leave-one-out {sum(r['loo_names_author']) / len(r['loo_names_author']):.3f}"
          + (f", one fresh leave-one-out run {fresh['names_author_one_run']:.3f}, all {fresh['runs']} averaged "
             f"{fresh['names_author_all_runs']:.3f}" if fresh else ""))
    print("misallocated revenue:")
    print(f"  equal split                       {r['equal_split']:.3f}")
    print(f"  pay-by-volume                     {r['pay_by_volume']:.3f}")
    print(f"  leave-one-out, one seed           " + ", ".join(f"{v:.3f}" for v in r["loo_one_seed"]))
    if r["exact_shapley_one_seed"]:
        values = r["exact_shapley_one_seed"] if r["seeds"] > 2 else r["exact_shapley_one_seed"][:1]
        print(f"  exact Shapley, one seed           " + ", ".join(f"{v:.3f}" for v in values)
              + "   (one seed against the other seeds: how far apart two runs of the truth are)")
    for size, row in (fresh["by_runs_averaged"].items() if fresh else ()):
        if size == fresh["runs"]:
            note = "all the runs" + (f"; redrawing the runs, 95% {row['low']:.3f} to {row['high']:.3f}" if size > 1 else "")
        elif row["low"] is not None:
            note = f"95% of subsets {row['low']:.3f} to {row['high']:.3f}; beats equal split {row['beats_equal_split']:.0%}"
        else:
            note = "mean over subsets of the runs"
        print(f"  leave-one-out, {size:>3} fresh runs     {row['mean']:.3f}   ({note}; {size * fresh['models_per_run']} models)")
    mc = r["monte_carlo"]
    for budget, used, value in zip(mc["budget"], mc["models_used"], mc["misallocated"]):
        print(f"  Monte Carlo Shapley, {budget:>4} models  {value:.3f}   (used {used:.0f} on average)")
    print("credit in 0.001 nats per character; rows: the author credited, columns: the author the text came from")
    matrix("exact Shapley", r["shapley_credit_by_text_author"], names)
    if fresh:
        matrix(f"leave-one-out, {fresh['runs']} fresh runs averaged", fresh["credit_by_text_author"], names)


def finite(run, file, tables):
    for label, table in tables:
        bad = int((~torch.isfinite(table)).sum())
        if bad:
            raise SystemExit(f"{run}/{file}: {bad} values of {label} are not finite (NaN or infinite). "
                             f"Every table below would be wrong, so none is printed.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--subsets", type=int, default=500)
    p.add_argument("--repeats", type=int, default=50)
    args = p.parse_args()
    run = Path(args.run)
    data, state, outputs = torch.load(args.data), torch.load(run / "utility.pt"), torch.load(run / "outputs.pt")
    names = state["authors"]
    n = len(names)
    finished = [s for s, done in enumerate(state["done"]) if done == (1 << n) - 1]
    if not finished:
        raise SystemExit(f"no finished seed yet: {state['done']} of {(1 << n) - 1} coalitions")
    finite(run, "utility.pt", [("held_out", state["held_out"][finished]), ("held_windows", state["held_windows"][finished])]
           + [(f"utility {name}", table[finished]) for name, table in state["utility"].items()])
    loo = torch.load(run / "loo_runs.pt") if (run / "loo_runs.pt").exists() else None
    if loo:
        if loo["authors"] != names or loo["steps"] != state["steps"] or list(loo["utility"]) != list(state["utility"]):
            raise SystemExit(f"{run}/loo_runs.pt was made for other authors, steps or output sets than utility.pt")
        finite(run, "loo_runs.pt", [("held_windows", loo["held_windows"])] + [(f"utility {k}", v) for k, v in loo["utility"].items()])
    sizes = [len(data["train"][a]) for a in names]
    window_author = state["window_author"]

    def per_author(windows):  # (..., windows) -> (..., authors): each author's held-out text is one text
        return torch.stack([windows[..., window_author == a].mean(-1) for a in range(n)], -1)

    results = [analyse("held-out text", state["held_out"][finished].double(), torch.arange(n),
                       per_author(loo["held_windows"].double()) if loo else None, sizes, names, args.subsets, args.repeats)]
    results[0]["shapley_names_author_per_window"] = float(
        (shapley(state["held_windows"][finished].double().mean(0)).argmax(0) == window_author).double().mean())
    owner = torch.tensor(outputs["prompt_author"])
    for name in outputs["sets"]:
        results.append(analyse(f"generated outputs {name}", state["utility"][name][finished].double(), owner,
                               loo["utility"][name].double() if loo else None, sizes, names, args.subsets, args.repeats))
    print(f"{run}: {n} authors, {state['steps']} fine-tune steps, seeds finished {finished}, coalitions done per seed "
          f"{state['done']}, {len(loo['held_windows']) if loo else 0} fresh leave-one-out runs")
    for r in results:
        show(r, names)
    print(f"\nheld-out text, window by window: exact Shapley names the window's author "
          f"{results[0]['shapley_names_author_per_window']:.3f} of the time")
    (run / "summary.json").write_text(json.dumps({"authors": names, "results": results}, indent=1))


if __name__ == "__main__":
    main()
