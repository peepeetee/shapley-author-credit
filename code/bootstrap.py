"""Bootstrap over training runs: how much the exact-Shapley truth, and each method's error against it, would
move if the runs had come out differently. Needs heldout.py's methods_held.pt (and any --extra files).

    python bootstrap.py data.pt run12 [--netting total|per-text|clip-sum] [--extra methods_trak.pt] [--out f.json]

Each of B resamples draws the runs with replacement, averages their utility tables, and recomputes the truth
(exact Shapley on that average) and every method that uses the run tables (leave-one-out averaged over the
resampled runs, and one-run leave-one-out averaged over them). Methods computed once on one model
(similarity, influence functions, LoGra, TRAK) and the fixed splits are scored against each resampled truth.
Reported: the mean and the 2.5th and 97.5th percentiles over resamples, and how often each method beats the
equal split. With 6 runs there are only 462 distinct resamples, so the percentiles are coarse. A resample
repeats runs, so leave-one-out averaged over it sees fewer distinct runs than the original and is noisier.
Also reported ("split runs"): every split of the runs into two halves, with the methods computed on one half
and the truth on the other, so that averaged leave-one-out shares no runs with the truth.
"""
import argparse
import json
from pathlib import Path

import torch

import hypotheses
from credit import leave_one_out, misallocated, pay_by_volume, shapley, shares


def summary(values):
    v = torch.as_tensor(values, dtype=torch.float64)
    lo, hi = torch.quantile(v, torch.tensor([0.025, 0.975], dtype=torch.float64), dim=0)
    return {"mean": v.mean(0).tolist(), "lo": lo.tolist(), "hi": hi.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--netting", choices=list(hypotheses.NETTING), default="total")
    p.add_argument("--extra", action="append", default=[])
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--out")
    args = p.parse_args()
    net = hypotheses.NETTING[args.netting]

    data = torch.load(args.data)
    run = Path(args.run)
    saved = torch.load(run / "utility.pt")
    seeds, names = saved["held_out"].double(), saved["authors"]
    s, n, k = len(seeds), len(names), seeds.shape[2]
    sizes = [len(data["train"][a]) for a in names]

    fixed = {"pay-by-volume": pay_by_volume(sizes)[:, None].expand(n, k).double(),
             "equal split": torch.ones(n, k, dtype=torch.float64)}
    for f in ["methods_held.pt", *args.extra]:
        for name, c in torch.load(run / f).items():
            fixed[name] = c.double()

    full_truth = net(shapley(seeds.mean(0)))
    loo_seed = [net(leave_one_out(t)) for t in seeds]
    g = torch.Generator().manual_seed(0)
    rows = {name: [] for name in [*fixed, "leave-one-out (resampled runs averaged)", "leave-one-out (one run)"]}
    truth_shares, truth_moves = [], []
    for _ in range(args.resamples):
        pick = torch.randint(s, (s,), generator=g)
        truth = net(shapley(seeds[pick].mean(0)))
        truth_shares.append(shares(truth))
        truth_moves.append(float(misallocated(truth, full_truth)))
        for name, c in fixed.items():
            rows[name].append(float(misallocated(net(c), truth)))
        rows["leave-one-out (resampled runs averaged)"].append(
            float(misallocated(net(leave_one_out(seeds[pick].mean(0))), truth)))
        rows["leave-one-out (one run)"].append(
            sum(float(misallocated(loo_seed[i], truth)) for i in pick.tolist()) / s)

    equal = torch.tensor(rows["equal split"])
    r = {"run": str(run), "runs": s, "netting": args.netting, "resamples": args.resamples, "authors": names,
         "truth_shares": summary(torch.stack(truth_shares)),
         "truth_vs_all_runs_truth": summary(truth_moves),
         "methods": {name: {**summary(v), "beats_equal_split": float((torch.tensor(v) < equal).double().mean())}
                     for name, v in rows.items()}}
    # Split runs: methods see only half the runs and the truth comes from the other half, so averaged
    # leave-one-out gets no advantage from sharing runs with the truth. Exact Shapley on the first half is the
    # noise floor: how far one half's truth lies from the other's.
    from itertools import combinations
    half = s // 2
    split = {name: [] for name in [*fixed, f"leave-one-out ({half} runs averaged)", "leave-one-out (one run)",
                                   f"exact Shapley ({half} runs averaged)"]}
    for a in combinations(range(s), half):
        b = [i for i in range(s) if i not in a][:half]
        a = list(a)
        truth = net(shapley(seeds[b].mean(0)))
        for name, c in fixed.items():
            split[name].append(float(misallocated(net(c), truth)))
        split[f"leave-one-out ({half} runs averaged)"].append(float(misallocated(net(leave_one_out(seeds[a].mean(0))), truth)))
        split["leave-one-out (one run)"].append(sum(float(misallocated(loo_seed[i], truth)) for i in a) / half)
        split[f"exact Shapley ({half} runs averaged)"].append(float(misallocated(net(shapley(seeds[a].mean(0))), truth)))
    equal = torch.tensor(split["equal split"])
    r["split_runs"] = {"half": half, "splits": len(equal),
                       "methods": {name: {**summary(v), "beats_equal_split": float((torch.tensor(v) < equal).double().mean())}
                                   for name, v in split.items()}}

    out = run / (args.out or f"bootstrap_held_{args.netting}.json")
    out.write_text(json.dumps(r, indent=1))
    print(f"{run}: {s} runs, {args.resamples} resamples, netting {args.netting}; wrote {out}")
    print(f"truth moves by {r['truth_vs_all_runs_truth']['mean']:.3f} on average "
          f"(95%: {r['truth_vs_all_runs_truth']['lo']:.3f} to {r['truth_vs_all_runs_truth']['hi']:.3f})")
    print(f"{'method':<42}{'misallocated':>13}{'95% range':>18}{'beats equal':>13}")
    for name, row in sorted(r["methods"].items(), key=lambda t: t[1]["mean"]):
        print(f"{name:<42}{row['mean']:>13.3f}{f'{row['lo']:.3f}-{row['hi']:.3f}':>18}{row['beats_equal_split']:>13.2f}")
    print(f"\nsplit runs: methods use {half} runs, truth the other {half} ({r['split_runs']['splits']} splits)")
    for name, row in sorted(r["split_runs"]["methods"].items(), key=lambda t: t[1]["mean"]):
        print(f"{name:<42}{row['mean']:>13.3f}{f'{row['lo']:.3f}-{row['hi']:.3f}':>18}{row['beats_equal_split']:>13.2f}")
    print("truth shares (mean, 95% range): " + ", ".join(
        f"{a} {m:.3f} [{lo:.3f}, {hi:.3f}]" for a, m, lo, hi in
        zip(names, r["truth_shares"]["mean"], r["truth_shares"]["lo"], r["truth_shares"]["hi"])))


if __name__ == "__main__":
    main()
