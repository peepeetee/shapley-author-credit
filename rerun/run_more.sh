#!/bin/bash
# Follow-on queue for the bigger-model rerun (written Dec 9, 2026, in the evening). It waits until
# run_rerun.sh has ended and then runs the steps named on the command line, in the order given:
#   3M-more    more seeds of the 3M model, one at a time, up to SEEDS3 seeds in all (default 4, so seeds 2 and 3,
#              about 7.9 h each), with summary-3seeds.txt and summary-4seeds.txt as each one finishes
#   10M        run_rerun.sh's own 10M step: seed 0 and 20 leave-one-out runs, then summary-seed0.txt (about 19 h)
#   10M-seed1  a second 10M seed (about 17 h), then summary-2seeds.txt
# If 10M is one of the steps, this script first takes runs/GO-10M away, so that run_rerun.sh does not start the
# 10M step itself when it gets to its end: the step then runs here, in its place in the order given.
# Every step saves as it goes and picks up where it stopped. After a crash, a sleep or a reboot, start the same
# line again. Start it from the repository root:
#     nohup bash rerun/run_more.sh 3M-more 10M >> runs/rerun-queue.log 2>&1 &
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # the repository root
cd "$ROOT" || exit 1
PY=${PY:-python3}   # any Python with PyTorch
DEVICE=${DEVICE:-mps}
BIG=${BIG:-CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=192 CREDIT_CTX=256}
TEN=${TEN:-CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=384 CREDIT_CTX=256}
SETS=${SETS:-32+32@0.7,128+128@0.7}
SEEDS3=${SEEDS3:-4}       # 3M seeds in all when 3M-more is done (two exist when this script is first used)
AT3=${AT3:-12}; AT10=${AT10:-8}   # coalitions trained together: the same as in run_rerun.sh, or rerun.py refuses
EXTRA=${EXTRA:-}          # extra rerun.py options (the cloud test: fewer authors, fewer steps)
WAIT=${WAIT:-30}          # seconds between tries of a failed step
POLL=${POLL:-60}          # seconds between looks at whether run_rerun.sh is still alive
export PYTHONUNBUFFERED=1 PYTHONPATH=code
R3=runs/3M-ctx256-11a-v2
R10=runs/10M-ctx256-11a
OLD=runs/3M-ctx256-11a    # the stopped run: its base model and its all-author model are reused

now() { date '+%m-%d %H:%M'; }

if [ $# -eq 0 ]; then echo "[$(now)] follow-on queue: name the steps (3M-more, 10M, 10M-seed1)"; exit 1; fi
for s in "$@"; do
  case $s in 3M-more|10M|10M-seed1) ;; *) echo "[$(now)] follow-on queue: unknown step $s, nothing started"; exit 1 ;; esac
done
command -v caffeinate > /dev/null && caffeinate -is -w $$ &   # keep the Mac awake while this script lives

step() {  # step NAME command...   (three tries; repeating a finished step costs seconds)
  local name=$1; shift
  for try in 1 2 3; do
    echo "[$(now)] start: $name (try $try)"
    if "$@"; then echo "[$(now)] done: $name"; return 0; fi
    sleep "$WAIT"
  done
  echo "[$(now)] FAILED three times: $name"
  return 1
}

summary() {  # summary "SIZES" RUN FILE
  if env $1 "$PY" rerun/summary.py data11.pt "$2" > "$2/$3" 2>&1
  then echo "[$(now)] wrote $2/$3"
  else echo "[$(now)] summary FAILED, see $2/$3"
  fi
}

first_queue() { pgrep -f "rerun/run_rerun.sh" > /dev/null; }

echo "[$(now)] follow-on queue: $*"
case " $* " in
  *" 10M "*)
    if [ -e runs/GO-10M ]; then
      rm -f runs/GO-10M && echo "[$(now)] took runs/GO-10M away: the 10M step runs in this queue, in the order above"
    fi ;;
esac
if first_queue; then
  echo "[$(now)] waiting for run_rerun.sh to end"
  while first_queue; do sleep "$POLL"; done
fi
echo "[$(now)] follow-on queue starts its steps"

failed=""
for s in "$@"; do
  case $s in
    3M-more)
      n=3
      while [ "$n" -le "$SEEDS3" ]; do
        step "3M seed $((n - 1))" env $BIG "$PY" -u rerun/rerun.py data11.pt $R3 --base $OLD/base.pt --full $OLD/full.pt \
             --sets $SETS --seeds $n --at-once $AT3 --device $DEVICE $EXTRA \
          && summary "$BIG" $R3 summary-${n}seeds.txt || { failed="$failed $s"; break; }
        n=$((n + 1))
      done ;;
    10M)
      bash rerun/run_rerun.sh 10M || failed="$failed $s" ;;
    10M-seed1)
      step "10M seed 1" env $TEN "$PY" -u rerun/rerun.py data11.pt $R10 --base pilot/10M-ctx256/base.pt \
           --sets $SETS --seeds 2 --at-once $AT10 --device $DEVICE $EXTRA \
        && summary "$TEN" $R10 summary-2seeds.txt || failed="$failed $s" ;;
  esac
done
if [ -n "$failed" ]; then echo "[$(now)] follow-on queue finished with failed steps:$failed"; exit 1; fi
echo "[$(now)] follow-on queue: all steps done"
