#!/bin/bash
# The bigger-model rerun (Dec 9, 2026) on the Mac: 3M model, 256-character context, the 11 authors of data11.pt.
# Every step saves as it goes and picks up where it stopped, so after a crash, a sleep or a reboot
# run this script again and it carries on. Start it from the repository root:
#     nohup bash rerun/run_rerun.sh >> runs/rerun-queue.log 2>&1 &
# Steps, in this order unless other steps are named on the command line
# (hours measured on this Mac: 13.2 s per fine-tune of the 3M model, 29.5 s of the 10M model):
#   3M-seed0   all 2,047 coalitions                                        about 7.9 h
#   3M-loo     50 fresh leave-one-out runs, then summary-seed0.txt         about 2.3 h
#   3M-seed1   the second seed, then summary-2seeds.txt                    about 7.9 h
#   small      0.8M model, 64 context (the old setting), the same authors:
#              2 seeds and 50 leave-one-out runs, then summary.txt         about 1.6 h
#   10M        seed 0 and 20 leave-one-out runs, then summary-seed0.txt    about 20 h
#              It runs last, and only if the file runs/GO-10M exists by then (touch runs/GO-10M) or if it is named.
# Example of another order:  bash rerun/run_rerun.sh 3M-seed0 3M-loo 10M
# The capital-letter settings below can be overridden from the environment; the cloud test does that
# to run this same file on a tiny model.
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # the repository root
cd "$ROOT" || exit 1
PY=${PY:-python3}   # any Python with PyTorch
DEVICE=${DEVICE:-mps}
BIG=${BIG:-CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=192 CREDIT_CTX=256}
SMALL=${SMALL:-CREDIT_LAYERS=4 CREDIT_HEADS=4 CREDIT_DIM=128 CREDIT_CTX=64}
TEN=${TEN:-CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=384 CREDIT_CTX=256}
SETS=${SETS:-32+32@0.7,128+128@0.7}
SMALL_SETS=${SMALL_SETS:-32+32@0.7}
LOO=${LOO:-50}            # leave-one-out runs for the 3M and 0.8M models
LOO10=${LOO10:-20}        # leave-one-out runs for the 10M model
AT3=${AT3:-12}; AT08=${AT08:-64}; AT10=${AT10:-8}   # coalitions trained together
EXTRA=${EXTRA:-}          # extra rerun.py options (the cloud test: fewer authors, fewer steps)
WAIT=${WAIT:-30}          # seconds between tries of a failed step
export PYTHONUNBUFFERED=1 PYTHONPATH=code
R3=runs/3M-ctx256-11a-v2
R08=runs/0.8M-ctx64-11a-v2
R10=runs/10M-ctx256-11a
OLD=runs/3M-ctx256-11a    # the stopped run: its base model and its all-author model are reused
command -v caffeinate > /dev/null && caffeinate -is -w $$ &   # keep the Mac awake while this script lives

now() { date '+%m-%d %H:%M'; }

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

run_step() {
  case $1 in
    3M-seed0)
      mkdir -p $R3
      step "3M seed 0" env $BIG "$PY" -u rerun/rerun.py data11.pt $R3 --base $OLD/base.pt --full $OLD/full.pt \
           --sets $SETS --seeds 1 --at-once $AT3 --device $DEVICE $EXTRA ;;
    3M-loo)
      step "3M, $LOO leave-one-out runs" env $BIG "$PY" -u rerun/loo_rerun.py data11.pt $R3 --runs $LOO --device $DEVICE \
        && summary "$BIG" $R3 summary-seed0.txt ;;
    3M-seed1)
      step "3M seed 1" env $BIG "$PY" -u rerun/rerun.py data11.pt $R3 --base $OLD/base.pt --full $OLD/full.pt \
           --sets $SETS --seeds 2 --at-once $AT3 --device $DEVICE $EXTRA \
        && summary "$BIG" $R3 summary-2seeds.txt ;;
    small)
      mkdir -p $R08
      step "0.8M baseline, 2 seeds" env $SMALL "$PY" -u rerun/rerun.py data11.pt $R08 --base pilot/0.8M-ctx64/base.pt \
           --sets $SMALL_SETS --seeds 2 --at-once $AT08 --device $DEVICE $EXTRA \
        && step "0.8M baseline, $LOO leave-one-out runs" env $SMALL "$PY" -u rerun/loo_rerun.py data11.pt $R08 --runs $LOO --device $DEVICE \
        && summary "$SMALL" $R08 summary.txt ;;
    10M)
      mkdir -p $R10
      step "10M seed 0" env $TEN "$PY" -u rerun/rerun.py data11.pt $R10 --base pilot/10M-ctx256/base.pt \
           --sets $SETS --seeds 1 --at-once $AT10 --device $DEVICE $EXTRA \
        && step "10M, $LOO10 leave-one-out runs" env $TEN "$PY" -u rerun/loo_rerun.py data11.pt $R10 --runs $LOO10 \
                --at-once $AT10 --device $DEVICE \
        && summary "$TEN" $R10 summary-seed0.txt ;;
    *)
      echo "[$(now)] unknown step: $1"; return 1 ;;
  esac
}

if [ $# -gt 0 ]; then STEPS="$*"; else STEPS="3M-seed0 3M-loo 3M-seed1 small"; fi
echo "[$(now)] queue: $STEPS (then 10M if runs/GO-10M exists)"
failed=""
for s in $STEPS; do
  run_step "$s" || { failed="$failed $s"; [ "$s" = 3M-seed0 ] && { echo "[$(now)] stopping: the later 3M steps need seed 0"; exit 1; }; }
done
case " $STEPS " in
  *" 10M "*) ;;
  *) if [ -e runs/GO-10M ]; then run_step 10M || failed="$failed 10M"; else echo "[$(now)] 10M not asked for (no runs/GO-10M)"; fi ;;
esac
if [ -n "$failed" ]; then echo "[$(now)] finished with failed steps:$failed"; exit 1; fi
echo "[$(now)] all steps done"
