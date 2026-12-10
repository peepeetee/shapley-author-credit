#!/bin/bash
# Checks for rerun.py on a tiny model (CPU). Each check prints PASS or FAIL.
set -u
ROOT0_=$(cd "$(dirname "$0")/.." && pwd)   # the repository root
PY=${PY:-python3}
DATA=${DATA:-$(pwd)/data11.pt}   # built by code/books.py
export CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=32 CREDIT_CTX=64 PYTHONPATH=$ROOT0_/code
SCRIPT=${1:-$ROOT0_/rerun/rerun.py}
OUT=${2:-${TMPDIR:-/tmp}/test_rerun}
rm -rf $OUT; mkdir -p $OUT
COMMON="--authors 4 --sets 16+16@0.7,32+32@1.0 --seeds 2 --steps 5 --base-steps 30 --at-once 4 --per-author 3 --device cpu"
$PY $SCRIPT $DATA $OUT/whole $COMMON > $OUT/whole.log 2>&1 || { echo "FAIL: uninterrupted run crashed"; tail -5 $OUT/whole.log; exit 1; }
# the same run, stopped after 2 chunks, then after 3 more, then finished
$PY $SCRIPT $DATA $OUT/parts $COMMON --stop-after 2 > $OUT/parts.log 2>&1
$PY $SCRIPT $DATA $OUT/parts $COMMON --stop-after 3 >> $OUT/parts.log 2>&1
$PY $SCRIPT $DATA $OUT/parts $COMMON >> $OUT/parts.log 2>&1 || { echo "FAIL: restarted run crashed"; tail -5 $OUT/parts.log; exit 1; }
$PY - $OUT <<'PY'
import sys, torch
out = sys.argv[1]
a, b = torch.load(out + "/whole/utility.pt"), torch.load(out + "/parts/utility.pt")
oa, ob = torch.load(out + "/whole/outputs.pt"), torch.load(out + "/parts/outputs.pt")
same_out = all(torch.equal(oa["sets"][k]["outputs"], ob["sets"][k]["outputs"]) for k in oa["sets"])
worst = max([float((a["utility"][k] - b["utility"][k]).abs().max()) for k in a["utility"]]
            + [float((a["held_out"] - b["held_out"]).abs().max()), float((a["held_windows"] - b["held_windows"]).abs().max())])
filled = all(bool((a["utility"][k][:, 1:].abs().sum(-1) > 0).all()) for k in a["utility"]) and a["done"] == [15, 15] == b["done"]
base_row = max(float(a["utility"][k][:, 0].abs().max()) for k in a["utility"])
seeds_differ = float((a["held_out"][0] - a["held_out"][1]).abs().max())
print(f"outputs identical: {same_out}; largest difference between whole and restarted tables: {worst:.2e}; "
      f"every coalition filled: {filled}; base row: {base_row}; seeds differ by up to {seeds_differ:.3f}")
ok = same_out and worst < 1e-5 and filled and base_row == 0 and seeds_differ > 1e-4
print("PASS: restart" if ok else "FAIL: restart")
PY
