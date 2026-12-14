#!/bin/bash
# Planted faults for test_dec13.sh: each mutant of run_dec13.sh must make the test print FAIL, and the
# unchanged script ("clean") must print PASS. Usage: test_dec13_mutants.sh NAME...
# Names: clean seeds2 loo-runs same-base base-seed0 ten-seeds1 no-pid-guard no-busy-guard overwrite order
ROOT0_=$(cd "$(dirname "$0")/.." && pwd)   # the repository root
PY=${PY:-python3}; W=${TMPDIR:-/tmp}
caught=0; tried=0
for name in "$@"; do
  dir=$W/mut13/$name; rm -rf $dir; mkdir -p $dir
  $PY - "$name" $dir/run_dec13.sh "$ROOT0_/rerun/run_dec13.sh" <<'PYEOF' || { echo "$name: could not make the mutant"; continue; }
import sys
name, out = sys.argv[1], sys.argv[2]
s = open(sys.argv[3]).read()
def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)
if name == "clean":
    pass
elif name == "seeds2":
    sub("--sets $SETS --seeds 3 --at-once $AT3", "--sets $SETS --seeds 2 --at-once $AT3")
elif name == "loo-runs":
    sub("data11.pt $R10 --runs $LOO10 \\", "data11.pt $R10 --runs $LOO \\")
elif name == "same-base":
    sub("--base-seed $BASE2_SEED \\", "--base $OLD/base.pt --base-seed $BASE2_SEED \\")
elif name == "base-seed0":
    sub("--base-seed $BASE2_SEED \\", "--base-seed 0 \\")
elif name == "ten-seeds1":
    sub("--sets $SETS --seeds 2 --at-once $AT10", "--sets $SETS --seeds 1 --at-once $AT10")
elif name == "no-pid-guard":
    sub("if [ -e $PIDFILE ]; then", "if false; then")
elif name == "no-busy-guard":
    sub('if [ -n "$busy" ]; then', "if false; then")
elif name == "overwrite":
    sub("summary-seed0-loo$LOO10.txt", "summary-seed0.txt")
    sub('  if [ -e "$2/$3" ]; then echo "[$(now)] kept $2/$3, which was already there"; return 0; fi\n', "")
elif name == "order":
    sub("    3M-base2)\n      mkdir -p $R3B", "    XX)\n      mkdir -p $R3B")
    sub('    10M-seed1)\n      step "10M seed 1"', '    3M-base2)\n      step "10M seed 1"')
    sub("    XX)\n      mkdir -p $R3B", "    10M-seed1)\n      mkdir -p $R3B")
else:
    raise SystemExit("unknown mutant " + name)
open(out, "w").write(s)
PYEOF
  bash $ROOT0_/rerun/test_dec13.sh $W/drv13m $dir/run_dec13.sh $W/fix13 > $dir/test.log 2>&1
  verdict=$(tail -1 $dir/test.log)
  echo "$name: $verdict"
  grep -n "^FAIL\|^FAIL " $dir/test.log | grep -v "FAIL: dec13 queue" | head -4 | sed 's/^/    /'
  if [ "$name" != clean ]; then
    tried=$((tried + 1)); [ "$verdict" = "FAIL: dec13 queue" ] && caught=$((caught + 1))
  fi
done
echo "mutants caught: $caught of $tried"
