#!/bin/zsh
# Author-signal test (Dec 9, 2026): does generated text carry its prompt's author, by model size and prompt length?
# Stages run one after another. Each writes pilot/<stage>/log.txt and signal.json, and a finished stage is skipped
# on a rerun. Usage: zsh pilot/run_pilot.sh [stage names...]   (no names = the five default stages, in order)
cd "$(dirname "$0")/.." || exit 1   # the repository root
PY=${PY:-python3}
T=pilot/signal_test.py
R3=runs/3M-ctx256-11a
export PYTHONUNBUFFERED=1

stage() {  # stage NAME args...
  local name=$1; shift
  [ -e pilot/$name/signal.json ] && { echo "skip $name (done)"; return 0; }
  mkdir -p pilot/$name
  echo "[$(date '+%m-%d %H:%M')] start $name"
  $PY -u $T data11.pt pilot/$name "$@" > pilot/$name/log.txt 2>&1
  local rc=$?
  echo "[$(date '+%m-%d %H:%M')] end $name rc=$rc"
}

run() {
  case $1 in
    3M-ctx256)   stage $1 --layers 6 --heads 6 --dim 192 --ctx 256 --base $R3/base.pt --gen $R3/full.pt --at-once 12 ;;
    0.8M-ctx64)  stage $1 --layers 4 --heads 4 --dim 128 --ctx 64 --base-steps 10000 --at-once 23 ;;
    0.8M-ctx256) stage $1 --layers 4 --heads 4 --dim 128 --ctx 256 --base-steps 20000 --at-once 12 ;;
    10M-ctx256)  stage $1 --layers 6 --heads 6 --dim 384 --ctx 256 --base-steps 20000 --at-once 8 ;;
    3M-ctx256-steps2000) stage $1 --layers 6 --heads 6 --dim 192 --ctx 256 --base $R3/base.pt --steps 2000 --at-once 12 ;;
    25M-ctx256)  stage $1 --layers 8 --heads 8 --dim 512 --ctx 256 --base-steps 20000 --at-once 4 ;;
    smoke)       rm -rf pilot/smoke; stage $1 --layers 2 --heads 2 --dim 64 --ctx 64 --smoke --at-once 23 ;;
    *) echo "unknown stage $1" ;;
  esac
}

if [ $# -eq 0 ]; then set -- 3M-ctx256 0.8M-ctx64 0.8M-ctx256 10M-ctx256 3M-ctx256-steps2000; fi
for s in "$@"; do run $s; done
echo "[$(date '+%m-%d %H:%M')] all requested stages done"
