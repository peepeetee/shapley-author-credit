#!/bin/bash
# End-to-end check of grad_rerun.py on a tiny run folder (4 authors, 4 seeds) against the scripts it stands in for:
# heldout.py (similarity, influence functions, LoGra) and the Nov 5 trak.py (one model and its ensemble).
# Usage: test_grad_e2e.sh ROOT [grad_rerun.py]     prints PASS or FAIL lines; exit code 0 only if all pass
# FAST=1 leaves out influence functions and the restart (for the planted faults, about a minute a run);
# SKIP_OLD=ROOT0 takes the old scripts' results from an earlier root instead of running them again.
set -u
ROOT0_=$(cd "$(dirname "$0")/.." && pwd)   # the repository root
T=$1; SCRIPT=${2:-$ROOT0_/rerun/grad_rerun.py}
SRC=${SRC:?set SRC to a finished tiny rerun.py run folder (4 authors, 4 seeds)}
PY=${PY:-python3}
HERE=$ROOT0_/rerun   # PYTHONPATH below also needs code/
TRAK=${TRAK:-$ROOT0_/rerun/trak_original.py}
DATA=${DATA:-$(pwd)/data11.pt}   # built by code/books.py
export CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=32 CREDIT_CTX=128 PYTHONPATH=$HERE:$ROOT0_/code PYTHONUNBUFFERED=1
rm -rf "$T"; mkdir -p "$T"; cd "$T" || exit 1
for d in old new restart; do cp -r "$SRC" $d; done
ok=1
if [ -z "${SKIP_OLD:-}" ]; then
  $PY $HERE/heldout.py $DATA old > old-heldout.log 2>&1 || { echo "FAIL: heldout.py did not run"; ok=0; }
  $PY $TRAK $DATA old --models 3 --steps 5 > old-trak.log 2>&1 || { echo "FAIL: trak.py did not run"; ok=0; }
else  # the old scripts' results from an earlier root (they do not depend on the script under test)
  cp "$SKIP_OLD"/old/methods_held.pt "$SKIP_OLD"/old/methods_trak.pt old/
fi
OPTS="--threads 4 --models 3 --if-models 2 --trak-file $TRAK"
[ -n "${FAST:-}" ] && OPTS="$OPTS --only similarity,logra,trak"   # FAST=1: no influence functions, no restart
$PY "$SCRIPT" $DATA new $OPTS > new.log 2>&1 || { echo "FAIL: grad_rerun.py did not run"; ok=0; }
stops=0
if [ -z "${FAST:-}" ]; then
  for i in 1 2 3 4 5 6 7 8 9 10; do
    $PY "$SCRIPT" $DATA restart $OPTS --stop-after 3 > restart-$i.log 2>&1 || { echo "FAIL: restart run $i"; ok=0; break; }
    grep -q "stopped early, as asked" restart-$i.log && stops=$((stops + 1)) || break
  done
fi
ls -l --time-style=full-iso new > before.txt
$PY "$SCRIPT" $DATA new --print > print.log 2>&1 || { echo "FAIL: --print did not run"; ok=0; }
ls -l --time-style=full-iso new > after.txt
cmp -s before.txt after.txt || { echo "FAIL: --print changed the run folder"; ok=0; }
sed -n '/^=== held-out text/,$p' new.log > table-new.txt
sed -n '/^=== held-out text/,$p' print.log > table-print.txt
[ -s table-new.txt ] && cmp -s table-new.txt table-print.txt || { echo "FAIL: --print's table is not the run's table"; ok=0; }
STOPS=$stops $PY $HERE/test_grad_e2e.py "$T" $TRAK $DATA || ok=0
[ $ok = 1 ] && echo "PASS: grad_rerun end to end" || echo "FAIL: grad_rerun end to end"
[ $ok = 1 ]
