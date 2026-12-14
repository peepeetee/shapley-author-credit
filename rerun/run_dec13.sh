#!/bin/bash
# More runs for the report (Dec 13, 2026). The user asked for them in this order: 1, 2, then 4, then 3 of the
# list in the project chat. The steps named on the command line run in the order given:
#   10M-loo50  30 more fresh leave-one-out runs of the 10M model (50 in all), then
#              summary-seed0-loo50.txt                                                      about 3.1 h
#   3M-seed2   a third seed of the 3M model, then summary-3seeds.txt                        about 7.9 h
#   3M-base2   the 3M model on a second base model, in its own run folder: a new 20,000-step base model
#              (base seed 1; the first one has base seed 0), one seed of all 2,047 coalitions with the same
#              fine-tuning batches as seed 0 on the first base model, 50 leave-one-out runs, then
#              summary-seed0.txt                                                            about 10.5 h
#   10M-seed1  a second seed of the 10M model, then summary-2seeds.txt                      about 16.8 h
# It starts nothing while another run is going. Every step saves as it goes and picks up where it stopped:
# after a crash, a sleep or a reboot, start the same line again. A step that fails three times is noted and
# the queue goes on to the next step. No file of the earlier runs is replaced, except summary.json, which is
# always the newest summary: the one that was there is kept as summary-before-dec13.json.
# Start it from the repository root:
#     nohup bash rerun/run_dec13.sh 10M-loo50 3M-seed2 3M-base2 10M-seed1 >> runs/rerun-queue.log 2>&1 &
# The capital-letter settings below can be overridden from the environment; the cloud test does that to run
# this same file on a tiny model.
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # the repository root
cd "$ROOT" || exit 1
PY=${PY:-python3}   # any Python with PyTorch
DEVICE=${DEVICE:-mps}
BIG=${BIG:-CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=192 CREDIT_CTX=256}
TEN=${TEN:-CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=384 CREDIT_CTX=256}
SETS=${SETS:-32+32@0.7,128+128@0.7}
LOO=${LOO:-50}            # leave-one-out runs on the second 3M base model
LOO10=${LOO10:-50}        # leave-one-out runs of the 10M model in all (20 exist when this script is first used)
AT3=${AT3:-12}; AT10=${AT10:-8}   # coalitions trained together: the same as in run_rerun.sh, or rerun.py refuses
BASE2_SEED=${BASE2_SEED:-1}       # seed of the second base model (rerun.py's default, 0, made the first one)
BASE_STEPS=${BASE_STEPS:-20000}   # training steps of the second base model, as for the first
EXTRA=${EXTRA:-}          # extra rerun.py options (the cloud test: fewer authors, fewer steps)
WAIT=${WAIT:-30}          # seconds between tries of a failed step
export PYTHONUNBUFFERED=1 PYTHONPATH=code
R3=runs/3M-ctx256-11a-v2
R3B=runs/3M-ctx256-11a-base2
R10=runs/10M-ctx256-11a
OLD=runs/3M-ctx256-11a    # the stopped run: its base model and its all-author model are reused by the 3M seeds
PIDFILE=runs/dec13-queue.pid

now() { date '+%m-%d %H:%M'; }

if [ $# -eq 0 ]; then echo "[$(now)] dec13 queue: name the steps (10M-loo50, 3M-seed2, 3M-base2, 10M-seed1)"; exit 1; fi
for s in "$@"; do
  case $s in 10M-loo50|3M-seed2|3M-base2|10M-seed1) ;; *) echo "[$(now)] dec13 queue: unknown step $s, nothing started"; exit 1 ;; esac
done

# Start nothing while another run is going: an earlier copy of this queue, one of the older queues, or one of
# the run programs. (The patterns are anchored at the start of the command line, so a shell command that only
# names one of these files does not count.)
if [ -e $PIDFILE ]; then
  other=$(cat $PIDFILE)
  if [ "$other" != "$$" ] && kill -0 "$other" 2> /dev/null && ps -o command= -p "$other" | grep -q "run_dec13.sh"; then
    echo "[$(now)] dec13 queue: this queue is already running (process $other), nothing started"; exit 1
  fi
fi
busy=$(pgrep -f "^[^ ]*bash rerun/run_(rerun|more)\.sh"; pgrep -f "^[^ ]*[Pp]ython[^ ]* (-u )?rerun/(rerun|loo_rerun|grad_rerun|summary)\.py")
if [ -n "$busy" ]; then
  echo "[$(now)] dec13 queue: another run is going (process $(echo $busy)), nothing started"; exit 1
fi
echo $$ > $PIDFILE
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

summary() {  # summary "SIZES" RUN FILE   (never replaces a summary text that is already there)
  if [ -e "$2/$3" ]; then echo "[$(now)] kept $2/$3, which was already there"; return 0; fi
  if [ -e "$2/summary.json" ] && [ ! -e "$2/summary-before-dec13.json" ]; then
    cp -p "$2/summary.json" "$2/summary-before-dec13.json"
  fi
  if env $1 "$PY" rerun/summary.py data11.pt "$2" > "$2/$3.part" 2>&1
  then mv "$2/$3.part" "$2/$3"; cp -p "$2/summary.json" "$2/${3%.txt}.json"; echo "[$(now)] wrote $2/$3"
  else echo "[$(now)] summary FAILED, see $2/$3.part"; return 1
  fi
}

echo "[$(now)] dec13 queue: $*"
failed=""
for s in "$@"; do
  case $s in
    10M-loo50)
      step "10M, leave-one-out runs up to $LOO10" env $TEN "$PY" -u rerun/loo_rerun.py data11.pt $R10 --runs $LOO10 \
           --at-once $AT10 --device $DEVICE \
        && summary "$TEN" $R10 summary-seed0-loo$LOO10.txt || failed="$failed $s" ;;
    3M-seed2)
      step "3M seed 2" env $BIG "$PY" -u rerun/rerun.py data11.pt $R3 --base $OLD/base.pt --full $OLD/full.pt \
           --sets $SETS --seeds 3 --at-once $AT3 --device $DEVICE $EXTRA \
        && summary "$BIG" $R3 summary-3seeds.txt || failed="$failed $s" ;;
    3M-base2)
      mkdir -p $R3B
      step "3M on base model 2, seed 0" env $BIG "$PY" -u rerun/rerun.py data11.pt $R3B --base-seed $BASE2_SEED \
           --base-steps $BASE_STEPS --sets $SETS --seeds 1 --at-once $AT3 --device $DEVICE $EXTRA \
        && step "3M on base model 2, $LOO leave-one-out runs" env $BIG "$PY" -u rerun/loo_rerun.py data11.pt $R3B \
                --runs $LOO --device $DEVICE \
        && summary "$BIG" $R3B summary-seed0.txt || failed="$failed $s" ;;
    10M-seed1)
      step "10M seed 1" env $TEN "$PY" -u rerun/rerun.py data11.pt $R10 --base pilot/10M-ctx256/base.pt \
           --sets $SETS --seeds 2 --at-once $AT10 --device $DEVICE $EXTRA \
        && summary "$TEN" $R10 summary-2seeds.txt || failed="$failed $s" ;;
  esac
done
rm -f $PIDFILE
if [ -n "$failed" ]; then echo "[$(now)] dec13 queue finished with failed steps:$failed"; exit 1; fi
echo "[$(now)] dec13 queue: all steps done"
