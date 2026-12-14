#!/bin/bash
# Cloud test of rerun/run_dec13.sh on a tiny model (CPU). Usage: test_dec13.sh ROOT [SCRIPT] [FIXTURE]
# FIXTURE is a tree in the state the Mac is in before the queue: run_rerun.sh has finished everything
# (3M with two seeds and leave-one-out runs, the 0.8M baseline, 10M with one seed and 2 leave-one-out runs).
# It is built once and copied for every test. The test then
#   1. shows that the queue starts nothing while a run program is alive, or while a copy of itself is alive;
#   2. kills the queue and its run program a few seconds in, and starts the same line again;
#   3. checks the order of the steps, every table, and that no earlier table or summary text changed.
set -u
T=$1; SCRIPT=${2:-rerun/run_dec13.sh}; FIX=${3:-${TMPDIR:-/tmp}/fix13}
ROOT0_=$(cd "$(dirname "$0")/.." && pwd)   # the repository root
export PY=${PY:-python3} DEVICE=cpu WAIT=1 POLL=1
export BIG="CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=32 CREDIT_CTX=128"
export SMALL="CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=32 CREDIT_CTX=64"
export TEN="CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=48 CREDIT_CTX=128"
export SETS=32+32@0.7,64+64@0.7 SMALL_SETS=32+32@0.7 LOO=3 AT3=4 AT08=4 AT10=4
export EXTRA="--authors 4 --steps 5 --per-author 3" BASE_STEPS=30 BASE2_SEED=1

if [ ! -e "$FIX/runs/rerun-queue.log" ]; then   # build the fixture: the first queue, with its 10M step
  rm -rf "$FIX"; mkdir -p "$FIX/runs"; cd "$FIX" || exit 1
  ln -s "$ROOT0_/code" code
  ln -s "${DATA:?set DATA to the path of data11.pt}" data11.pt
  ln -s "$ROOT0_/rerun" rerun
  SRC=${FIXTURE:?set FIXTURE to a folder with a tiny pilot/ and runs/3M-ctx256-11a/ (base.pt, full.pt)}
  cp -r "$SRC/pilot" .
  cp -r "$SRC/runs/3M-ctx256-11a" runs/
  touch runs/GO-10M
  ROOT=$FIX LOO10=2 bash rerun/run_rerun.sh >> runs/rerun-queue.log 2>&1
  tail -1 runs/rerun-queue.log | grep -q "all steps done" || { echo "FAIL: the fixture's first queue did not finish"; exit 1; }
fi
if [ ! -e "$FIX/runs/ref-b/base.pt" ]; then   # two reference base models with base seed 0 (the default), to show what the base seed changes
  cd "$FIX" || exit 1
  for r in ref-a ref-b; do
    rm -rf runs/$r
    env $BIG PYTHONPATH=code $PY rerun/rerun.py data11.pt runs/$r --base-seed 0 --base-steps $BASE_STEPS --sets $SETS --seeds 0 \
        --at-once $AT3 --device cpu $EXTRA > runs/$r.log 2>&1 || { echo "FAIL: reference base $r"; tail -3 runs/$r.log; exit 1; }
  done
fi

rm -rf "$T"; cp -a "$FIX" "$T"; cd "$T" || exit 1
export ROOT=$T LOO10=5
L=runs/rerun-queue.log
before=$(grep -c "" $L)
md5sum runs/10M-ctx256-11a/summary-seed0.txt runs/3M-ctx256-11a-v2/summary-seed0.txt runs/3M-ctx256-11a-v2/summary-2seeds.txt \
       runs/0.8M-ctx64-11a-v2/summary.txt > runs/before.md5
cp runs/10M-ctx256-11a/utility.pt runs/before-10M-utility.pt; cp runs/10M-ctx256-11a/loo_runs.pt runs/before-10M-loo.pt
cp runs/3M-ctx256-11a-v2/utility.pt runs/before-3M-utility.pt; cp runs/3M-ctx256-11a-v2/loo_runs.pt runs/before-3M-loo.pt
ALL="10M-loo50 3M-seed2 3M-base2 10M-seed1"
ok=1

# 1a. a run program is alive: nothing may start
bash -c 'exec -a "/x/venv/bin/python -u rerun/rerun.py data11.pt" sleep 3' &
fake=$!
sleep 0.5
bash "$SCRIPT" $ALL >> $L 2>&1; code=$?
[ $code = 1 ] && tail -1 $L | grep -q "another run is going" || { echo "FAIL: started beside a run program (exit $code)"; ok=0; }
wait $fake
# 1b. the pid file names a live copy of this queue (no run program alive): nothing may start
bash -c 'exec -a "bash rerun/run_dec13.sh fake" sleep 3' &
fakeq=$!
echo $fakeq > runs/dec13-queue.pid
sleep 0.5
bash "$SCRIPT" $ALL >> runs/fakeq.log 2>&1; code=$?
[ $code = 1 ] && grep -q "already running (process $fakeq)" runs/fakeq.log || { echo "FAIL: started although the pid file names a live queue (exit $code)"; ok=0; }
wait $fakeq
# 1b2. a shell command that only names the files is not a run program: the queue must start
bash -c 'sleep 600; : rerun/rerun.py rerun/loo_rerun.py python -u rerun/rerun.py bash rerun/run_rerun.sh' > /dev/null 2>&1 &
decoy=$!
nohup bash "$SCRIPT" $ALL >> $L 2>&1 &
q1=$!
sleep 1
# 1c. a second copy while the first is alive: nothing may start
bash "$SCRIPT" $ALL >> runs/second.log 2>&1; code=$?
[ $code = 1 ] && grep -q "already running" runs/second.log || { echo "FAIL: a second copy started (exit $code)"; cat runs/second.log; ok=0; }
# 2. kill the queue and its run program, then start the same line again
sleep ${KILL_AFTER:-3}
kill -STOP $q1 2> /dev/null   # stopped first, so that it cannot start another program while its children are killed
pkill -KILL -P $q1; kill -KILL $q1 2> /dev/null; wait $q1 2> /dev/null
pkill -P $decoy 2> /dev/null; kill $decoy 2> /dev/null
killed_at=$(grep -c "" $L)
grep -q "dec13 queue: all steps done" $L && echo "note: the queue had already finished when it was killed (the restart is then a repeat)"
bash "$SCRIPT" $ALL >> $L 2>&1; code=$?
[ $code = 0 ] || { echo "FAIL: the restarted queue ended with exit $code"; ok=0; }

echo "=== queue log (bracketed lines of this test)"
tail -n +$((before + 1)) $L | grep -n "^\["
echo "=== checks"
tail -n +$((before + 1)) $L > runs/this.log
line() { grep -n -F "$1" runs/this.log | tail -1 | cut -d: -f1; }   # last line with this text
d1=$(line "done: 10M, leave-one-out runs up to 5"); w1=$(line "wrote runs/10M-ctx256-11a/summary-seed0-loo5.txt")
d2=$(line "done: 3M seed 2"); w2=$(line "wrote runs/3M-ctx256-11a-v2/summary-3seeds.txt")
d4=$(line "done: 3M on base model 2, seed 0"); d4l=$(line "done: 3M on base model 2, 3 leave-one-out runs")
w4=$(line "wrote runs/3M-ctx256-11a-base2/summary-seed0.txt")
d3=$(line "done: 10M seed 1"); w3=$(line "wrote runs/10M-ctx256-11a/summary-2seeds.txt")
last=$(tail -1 $L)
echo "lines: 10M runs ${d1:-none}/${w1:-none}, 3M seed 2 ${d2:-none}/${w2:-none}, base 2 ${d4:-none}/${d4l:-none}/${w4:-none}, 10M seed 1 ${d3:-none}/${w3:-none}; killed at line $((killed_at - before))"
[ -n "$d1" ] && [ -n "$w1" ] && [ -n "$d2" ] && [ -n "$w2" ] && [ -n "$d4" ] && [ -n "$d4l" ] && [ -n "$w4" ] && [ -n "$d3" ] && [ -n "$w3" ] \
  && [ "$d1" -lt "$w1" ] && [ "$w1" -lt "$d2" ] && [ "$d2" -lt "$w2" ] && [ "$w2" -lt "$d4" ] && [ "$d4" -lt "$d4l" ] && [ "$d4l" -lt "$w4" ] \
  && [ "$w4" -lt "$d3" ] && [ "$d3" -lt "$w3" ] || { echo "FAIL: order is not 10M runs, 3M seed 2, base 2, 10M seed 1, each with its summary"; ok=0; }
[ "$last" != "${last%dec13 queue: all steps done}" ] || { echo "FAIL: last line is: $last"; ok=0; }
grep -q "FAILED" runs/this.log && { echo "FAIL: a step failed"; ok=0; }
[ "$(grep -c "dec13 queue: 10M-loo50 3M-seed2 3M-base2 10M-seed1" runs/this.log)" = 2 ] || { echo "FAIL: the queue did not start exactly twice"; ok=0; }
md5sum -c runs/before.md5 > runs/md5-check.txt 2>&1 || { echo "FAIL: an earlier summary text changed"; cat runs/md5-check.txt; ok=0; }
[ -e $T/runs/dec13-queue.pid ] && { echo "FAIL: the pid file is still there"; ok=0; }
head -1 runs/10M-ctx256-11a/summary-seed0-loo5.txt | grep -q "seeds finished \[0\].* 5 fresh leave-one-out runs" || { echo "FAIL: 10M summary with 5 runs: $(head -1 runs/10M-ctx256-11a/summary-seed0-loo5.txt)"; ok=0; }
head -1 runs/3M-ctx256-11a-v2/summary-3seeds.txt | grep -q "seeds finished \[0, 1, 2\].* 3 fresh leave-one-out runs" || { echo "FAIL: 3M three-seed summary: $(head -1 runs/3M-ctx256-11a-v2/summary-3seeds.txt)"; ok=0; }
head -1 runs/3M-ctx256-11a-base2/summary-seed0.txt | grep -q "seeds finished \[0\].* 3 fresh leave-one-out runs" || { echo "FAIL: base 2 summary: $(head -1 runs/3M-ctx256-11a-base2/summary-seed0.txt)"; ok=0; }
head -1 runs/10M-ctx256-11a/summary-2seeds.txt | grep -q "seeds finished \[0, 1\].* 5 fresh leave-one-out runs" || { echo "FAIL: 10M two-seed summary: $(head -1 runs/10M-ctx256-11a/summary-2seeds.txt)"; ok=0; }
for f in runs/10M-ctx256-11a/summary-before-dec13.json runs/3M-ctx256-11a-v2/summary-before-dec13.json runs/10M-ctx256-11a/summary-seed0-loo5.json \
         runs/3M-ctx256-11a-v2/summary-3seeds.json runs/3M-ctx256-11a-base2/summary-seed0.json runs/10M-ctx256-11a/summary-2seeds.json; do
  [ -s $f ] || { echo "FAIL: $f is missing"; ok=0; }
done
$PY - <<'PY' || ok=0
import sys, torch
L = torch.load
ok = True
def check(name, cond):
    global ok
    print(("ok   " if cond else "FAIL ") + name)
    ok = ok and bool(cond)
u3, b3 = L("runs/3M-ctx256-11a-v2/utility.pt"), L("runs/before-3M-utility.pt")
u10, b10 = L("runs/10M-ctx256-11a/utility.pt"), L("runs/before-10M-utility.pt")
l10, bl10 = L("runs/10M-ctx256-11a/loo_runs.pt"), L("runs/before-10M-loo.pt")
l3, bl3 = L("runs/3M-ctx256-11a-v2/loo_runs.pt"), L("runs/before-3M-loo.pt")
ub, lb = L("runs/3M-ctx256-11a-base2/utility.pt"), L("runs/3M-ctx256-11a-base2/loo_runs.pt")
check("before: 3M had two seeds and 3 runs, 10M one seed and 2 runs", b3["done"] == [15, 15] and b10["done"] == [15] and len(bl10["held_windows"]) == 2 and len(bl3["held_windows"]) == 3)
check("3M: three finished seeds", u3["done"] == [15, 15, 15])
check("3M: seeds 0 and 1 unchanged", torch.equal(u3["held_windows"][:2], b3["held_windows"]) and all(torch.equal(u3["utility"][k][:2], b3["utility"][k]) for k in b3["utility"]))
check("3M: seed 2 filled and different from seeds 0 and 1", bool((u3["held_out"][2, 1:].abs().sum(-1) > 0).all()) and float((u3["held_out"][2] - u3["held_out"][0]).abs().max()) > 1e-4 and float((u3["held_out"][2] - u3["held_out"][1]).abs().max()) > 1e-4)
check("3M: leave-one-out runs unchanged", torch.equal(l3["held_windows"], bl3["held_windows"]))
check("10M: 5 leave-one-out runs, the first 2 unchanged", len(l10["held_windows"]) == 5 and torch.equal(l10["held_windows"][:2], bl10["held_windows"]) and all(torch.equal(l10["utility"][k][:2], bl10["utility"][k]) for k in bl10["utility"]))
check("10M: the 3 new runs filled and different from each other", bool((l10["held_windows"][2:].abs().sum(-1) > 0).all()) and float((l10["held_windows"][2] - l10["held_windows"][3]).abs().max()) > 1e-4)
check("10M: two finished seeds, seed 0 unchanged, seed 1 different", u10["done"] == [15, 15] and torch.equal(u10["held_windows"][0], b10["held_windows"][0]) and float((u10["held_out"][1] - u10["held_out"][0]).abs().max()) > 1e-4)
check("base 2: one finished seed, 3 leave-one-out runs, same authors, steps and seed offset as the first 3M run", ub["done"] == [15] and len(lb["held_windows"]) == 3 and ub["authors"] == u3["authors"] and ub["steps"] == u3["steps"] and ub["seed_offset"] == u3["seed_offset"] == 0 and ub["at_once"] == u3["at_once"])
sd = lambda p: L(p, map_location="cpu")
same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)
ra, rb, new, old = sd("runs/ref-a/base.pt"), sd("runs/ref-b/base.pt"), sd("runs/3M-ctx256-11a-base2/base.pt"), sd("runs/3M-ctx256-11a-v2/base.pt")
check("base seed 0 twice gives the same base model (so a difference below comes from the seed)", same(ra, rb))
check("base 2 differs from the base-seed-0 model and from the first run's base model", not same(new, ra) and not same(new, old))
check("the first 3M run still has its own base model", same(old, sd("runs/3M-ctx256-11a/base.pt")))
check("base 2 tables differ from the first base model's seed 0", float((ub["held_out"][0] - u3["held_out"][0]).abs().max()) > 1e-4)
sys.exit(0 if ok else 1)
PY
[ $ok = 1 ] && echo "PASS: dec13 queue" || echo "FAIL: dec13 queue"
