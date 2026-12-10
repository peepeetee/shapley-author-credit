"""The comparisons of test_grad_e2e.sh. Usage: test_grad_e2e.py ROOT trak.py data

Where both sides use the same saved model and no second derivative, the tables must be equal bit for bit.
Fine-tuning and influence functions are not repeatable to the last bit from one process to the next on several
threads (measured here: weights of the more models up to 2e-5 apart after 5 steps, credit tables up to 7e-7 apart
in relative terms), so wherever a second fine-tune or a second influence run is on one side, "equal" means a
largest relative gap under TOLERANCE. The planted faults of test_mutants.sh move the tables by far more.
"""
import importlib.util
import json
import math
import os
import statistics
import sys
from pathlib import Path

import torch

import coalitions as C
from credit import shapley
from influence import author_influence
from logra import author_logra
from model import CTX, BatchedTinyGPT

root, trak_file, data_file = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("trak_file", trak_file)
trak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trak)
ok = True
TOLERANCE = 1e-4


def check(good, text):
    global ok
    print(("ok    " if good else "FAIL  ") + text)
    ok = ok and bool(good)


def gap(a, b):
    return float((a - b).abs().max() / b.abs().max())


FAST = bool(os.environ.get("FAST"))  # no influence functions and no restart
old, new = (torch.load(root / d / "methods_held.pt") for d in ("old", "new"))
old_trak = torch.load(root / "old" / "methods_trak.pt")
runs_new = torch.load(root / "new" / "methods_grad_runs.pt")
expected = ["text similarity", "LoGra", "TRAK, 1 model", "influence functions", "TRAK, 3 models"]
if FAST:
    expected.remove("influence functions")
check(list(new) == expected, f"methods on the all-author model: {list(new)}")
check(torch.equal(old["text similarity"], new["text similarity"]), "text similarity equals heldout.py's, bit for bit")
check(torch.equal(old["LoGra"], new["LoGra"]), "LoGra equals heldout.py's, bit for bit")
if not FAST:
    g = gap(new["influence functions"], old["influence functions"])
    corr = float(torch.corrcoef(torch.stack([new["influence functions"].flatten(), old["influence functions"].flatten()]))[0, 1])
    check(g < 0.02 and corr > 0.9999, f"influence functions against heldout.py's: largest relative gap {g:.1e}, correlation {corr:.6f}")
check(torch.equal(old_trak["TRAK, 1 model"], new["TRAK, 1 model"]), "TRAK on the all-author model equals trak.py's, bit for bit")
g = gap(new["TRAK, 3 models"], old_trak["TRAK, 3 models"])
check(g < TOLERANCE, f"TRAK over 3 more models against trak.py's ensemble (each fine-tuned its own 3): largest relative gap {g:.1e}")

# the methods on the more models, recomputed here with the old functions and heldout.py's own sampling lines
data, state = torch.load(data_file), torch.load(root / "new" / "utility.pt")
names = state["authors"]
n = len(names)
held, owner = C.held_out_windows(data, names, "cpu")
sizes = [len(data["train"][a]) for a in names]


def windows_for(total, minimum):  # gradient_intervals.py
    g = torch.Generator().manual_seed(0)
    out = []
    for a, size in zip(names, sizes):
        starts = torch.randint(size - CTX - 1, (max(minimum, round(total * size / sum(sizes))),), generator=g)
        out.append(data["train"][a].long()[starts[:, None] + torch.arange(CTX + 1)])
    return out


def per_author(credit):
    return torch.stack([credit[:, owner == b].mean(1) for b in range(n)], 1).double()


more = torch.load(root / "new" / "grad_models.pt")
batch = BatchedTinyGPT(more["count"])
batch.load_state_dict(more["state"])
check(more["count"] == 3 and more["steps"] == state["steps"] == 5, f"3 more models of {more['steps']} steps, as the run's")
check(sorted(runs_new) == ["LoGra", "TRAK, 1 model"] + ([] if FAST else ["influence functions"])
      and [sorted(runs_new[k]) for k in sorted(runs_new)] == [[0, 1, 2], [0, 1, 2]] + ([] if FAST else [[0, 1]]),
      f"on more models: { {k: sorted(v) for k, v in runs_new.items()} }")
for m in range(3):
    one = trak.slot(batch, m)
    check(torch.equal(runs_new["LoGra"][m], per_author(author_logra(one, windows_for(256, 8), held, 1))),
          f"model {m}: LoGra equals logra.author_logra on that model")
    check(torch.equal(runs_new["TRAK, 1 model"][m], per_author(trak.author_trak([one], windows_for(2048, 32), held, 1024, seed=100 + m))),
          f"model {m}: TRAK equals trak.author_trak on that model")
    if m < 2 and not FAST:
        want = per_author(author_influence(one, windows_for(256, 8), held, prompt=1))
        g = gap(runs_new["influence functions"][m], want)
        check(g < 0.02, f"model {m}: influence functions against influence.author_influence, largest relative gap {g:.1e}")
check(not torch.equal(runs_new["LoGra"][0], runs_new["LoGra"][1]) and not torch.equal(runs_new["LoGra"][0], new["LoGra"]),
      "the more models differ from each other and from the all-author model")

# the restart
if not FAST:
    stops = int(os.environ.get("STOPS", 0))
    again, runs_again = torch.load(root / "restart" / "methods_held.pt"), torch.load(root / "restart" / "methods_grad_runs.pt")
    same = list(new) == list(again) and sorted(runs_new) == sorted(runs_again) and all(
        sorted(runs_new[k]) == sorted(runs_again[k]) for k in runs_new)
    worst = max([gap(again[k], new[k]) for k in new] + [gap(runs_again[k][m], runs_new[k][m]) for k in runs_new for m in runs_new[k]]) if same else float("nan")
    exact = same and all(torch.equal(new[k], again[k]) for k in ("text similarity", "LoGra", "TRAK, 1 model"))
    check(stops >= 3 and same and exact and worst < TOLERANCE,
          f"stopped {stops} times (and killed once) and picked up: same tables as the one-go run, largest relative gap {worst:.1e}; "
          f"similarity, LoGra and TRAK on the all-author model bit for bit")

# the grading, recomputed by hand from the tables
summary = json.loads((root / "new" / "grad_summary.json").read_text())
finished = [s for s, done in enumerate(state["done"]) if done == (1 << n) - 1]
truth = shapley(state["held_out"][finished].double().mean(0)).sum(1).tolist()


def split(total):
    paid = [max(v, 0.0) for v in total]
    return [v / sum(paid) for v in paid]


def misallocated(total):
    return 0.5 * sum(abs(a - b) for a, b in zip(split(total), split(truth)))


check(finished == [0, 1, 2, 3] == summary["seeds"], f"graded against the finished seeds {summary['seeds']}")
worst = max(abs(summary["methods"][k]["misallocated"] - misallocated(new[k].sum(1).tolist())) for k in new)
check(worst < 1e-12 and len(summary["methods"]) == len(expected), f"misallocated revenue of each method recomputed by hand: largest difference {worst:.1e}")
check(abs(summary["equal_split"] - misallocated([1.0] * n)) < 1e-12 and abs(summary["pay_by_volume"] - misallocated(sizes)) < 1e-12,
      "equal split and pay-by-volume recomputed by hand")
runs_summary = json.loads((root / "new" / "summary.json").read_text())["results"][0] if (root / "new" / "summary.json").exists() else None
if runs_summary:
    loo = runs_summary["loo_fresh_runs"]
    check(abs(summary["equal_split"] - runs_summary["equal_split"]) < 1e-12
          and abs(summary["pay_by_volume"] - runs_summary["pay_by_volume"]) < 1e-12
          and abs(summary["loo_all_runs"] - loo["by_runs_averaged"][str(loo["runs"])]["mean"]) < 1e-12
          and max(abs(a - b) for a, b in zip(summary["shapley_shares"], runs_summary["shapley_shares"])) < 1e-12
          and max(abs(a - b) for a, b in zip(summary["loo_shares"], loo["shares_all_runs"])) < 1e-12,
          "equal split, pay-by-volume, averaged leave-one-out and the shares equal summary.py's")
else:
    check(False, "no summary.json to compare with")
t95 = {1: 12.706, 2: 4.303}
for name, m in summary["more_models"].items():
    errors = [misallocated(runs_new[name][i].sum(1).tolist()) for i in sorted(runs_new[name])]
    half = t95[len(errors) - 1] * statistics.stdev(errors) / math.sqrt(len(errors))
    check(max(abs(a - b) for a, b in zip(errors, m["misallocated"])) < 1e-12 and abs(statistics.mean(errors) - m["mean"]) < 1e-12
          and abs(half - m["half_width_95"]) < 1e-9, f"{name}: spread over {len(errors)} models recomputed by hand "
          f"({m['mean']:.3f} +/- {m['half_width_95']:.3f})")
for name in new:
    want_loo = 0.5 * sum(abs(a - b) for a, b in zip(split(new[name].sum(1).tolist()), summary["loo_shares"]))
    want_volume = 0.5 * sum(abs(a - b) for a, b in zip(split(new[name].sum(1).tolist()), split(sizes)))
    top = sum(int(max(range(n), key=lambda a: float(new[name][a, b])) == b) for b in range(n))
    m = summary["methods"][name]
    check(abs(m["from_loo"] - want_loo) < 1e-12 and abs(m["from_volume"] - want_volume) < 1e-12 and m["names_author"] == top,
          f"{name}: distance from leave-one-out and from volume, own-author count ({top} of {n}) recomputed by hand")
sys.exit(0 if ok else 1)
