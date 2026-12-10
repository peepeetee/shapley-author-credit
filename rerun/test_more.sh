#!/bin/bash
# Cloud test of rerun/run_more.sh on a tiny model (CPU). Usage: test_more.sh ROOT SCRIPT
# It starts run_rerun.sh (with runs/GO-10M set), then SCRIPT "3M-more 10M" two seconds later, and waits for both.
set -u
ROOT0_=$(cd "$(dirname "$0")/.." && pwd)   # the repository root
T=$1; MORE=${2:-rerun/run_more.sh}
rm -rf "$T"; mkdir -p "$T/runs"; cd "$T" || exit 1
ln -s "$ROOT0_/code" code
ln -s "${DATA:?set DATA to the path of data11.pt}" data11.pt
ln -s "$ROOT0_/rerun" rerun
FIX=${FIXTURE:?set FIXTURE to a folder with a tiny pilot/ and runs/3M-ctx256-11a/ (base.pt, full.pt)}
cp -r "$FIX/pilot" .
cp -r "$FIX/runs/3M-ctx256-11a" runs/
touch runs/GO-10M
export ROOT=$T PY=${PY:-python3} DEVICE=cpu WAIT=1 POLL=1
export BIG="CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=32 CREDIT_CTX=128"
export SMALL="CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=32 CREDIT_CTX=64"
export TEN="CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=48 CREDIT_CTX=128"
export SETS=32+32@0.7,64+64@0.7 SMALL_SETS=32+32@0.7 LOO=3 LOO10=2 AT3=4 AT08=4 AT10=4
export EXTRA="--authors 4 --steps 5 --per-author 3"
nohup bash rerun/run_rerun.sh >> runs/rerun-queue.log 2>&1 &
sleep 2
nohup bash "$MORE" 3M-more 10M >> runs/rerun-queue.log 2>&1 &
wait
echo "=== queue log (bracketed lines)"
grep -n "^\[" runs/rerun-queue.log
echo "=== checks"
L=runs/rerun-queue.log
line() { grep -n -m1 -F "$1" $L | cut -d: -f1; }
first_end=$(line "all steps done")
more_start=$(line "follow-on queue starts its steps")
s2=$(line "start: 3M seed 2"); s3=$(line "start: 3M seed 3"); d3=$(line "done: 3M seed 3")
ten=$(line "start: 10M seed 0"); ten_count=$(grep -c -F "start: 10M seed 0 (try 1)" $L)
w3=$(line "wrote runs/3M-ctx256-11a-v2/summary-3seeds.txt"); w4=$(line "wrote runs/3M-ctx256-11a-v2/summary-4seeds.txt")
wten=$(line "wrote runs/10M-ctx256-11a/summary-seed0.txt")
last=$(tail -1 $L)
echo "lines: first queue ended ${first_end:-none}, follow-on started ${more_start:-none}, seed 2 ${s2:-none}, seed 3 ${s3:-none} (done ${d3:-none}), 10M ${ten:-none} (started $ten_count times), summaries ${w3:-none} ${w4:-none} ${wten:-none}"
ok=1
[ -n "$first_end" ] && [ -n "$more_start" ] && [ "$first_end" -lt "$more_start" ] || { echo "FAIL: the follow-on did not wait for run_rerun.sh"; ok=0; }
[ -n "$s2" ] && [ -n "$s3" ] && [ -n "$d3" ] && [ -n "$ten" ] && [ "$more_start" -lt "$s2" ] && [ "$s2" -lt "$s3" ] && [ "$d3" -lt "$ten" ] || { echo "FAIL: order is not 3M seed 2, 3M seed 3, then 10M"; ok=0; }
[ "$ten_count" = 1 ] || { echo "FAIL: the 10M step was started $ten_count times"; ok=0; }
[ -n "$w3" ] && [ -n "$w4" ] && [ -n "$wten" ] || { echo "FAIL: a summary is missing"; ok=0; }
[ "$last" != "${last%follow-on queue: all steps done}" ] || { echo "FAIL: last line is: $last"; ok=0; }
grep -q "FAILED" $L && { echo "FAIL: a step failed"; ok=0; }
[ -e runs/GO-10M ] && { echo "FAIL: runs/GO-10M is still there"; ok=0; }
$PY - <<'PY' || ok=0
import torch, sys
a = torch.load("runs/3M-ctx256-11a-v2/utility.pt")
t = torch.load("runs/10M-ctx256-11a/utility.pt")
good = a["done"] == [15, 15, 15, 15] and t["done"] == [15] and a["held_out"].shape[0] == 4
filled = bool((a["held_out"][:, 1:].abs().sum(-1) > 0).all())
print(f"3M done {a['done']}, 10M done {t['done']}, every 3M coalition filled: {filled}")
sys.exit(0 if good and filled else 1)
PY
[ $ok = 1 ] && echo "PASS: follow-on queue" || echo "FAIL: follow-on queue"
