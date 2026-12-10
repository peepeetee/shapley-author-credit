#!/bin/bash
# Planted faults: each copy of grad_rerun.py with one fault must FAIL the check named for it.
# Usage: test_mutants.sh unit|e2e [ROOT0]     (ROOT0: a finished test_grad_e2e.sh root, for the old scripts' results)
set -u
ROOT0_=$(cd "$(dirname "$0")/.." && pwd)   # the repository root
HERE=$ROOT0_/rerun; PY=${PY:-python3}; M=${TMPDIR:-/tmp}/grad_mutants; mkdir -p $M
mutant() {  # mutant NAME 'old text' 'new text'   -> $M/NAME.py, or exit if the old text is not there exactly once
  OLD="$2" NEW="$3" SRC_FILE="$HERE/grad_rerun.py" $PY - "$M/$1.py" <<'PY' || exit 1
import os, sys
s = open(os.environ["SRC_FILE"]).read()
old, new = os.environ["OLD"], os.environ["NEW"]
if s.count(old) != 1:
    sys.exit(f"mutant {sys.argv[1]}: the text to change occurs {s.count(old)} times")
open(sys.argv[1], "w").write(s.replace(old, new))
PY
}
caught=0; tried=0
if [ "$1" = unit ]; then
  mutant u1-last-chunk 'for lo in range(0, len(windows), at_once):
        chunk = windows[lo:lo + at_once]
        logits = model(chunk[None, :, :-1])[0].reshape(-1, VOCAB)' 'for lo in range(0, len(windows) - at_once + 1, at_once):
        chunk = windows[lo:lo + at_once]
        logits = model(chunk[None, :, :-1])[0].reshape(-1, VOCAB)'
  mutant u2-no-damping 'out = damping * x' 'out = 0 * x'
  mutant u3-token-weight 'torch.full((len(w),), wt / (len(w) * tokens), dtype=dtype)' 'torch.full((len(w),), wt / tokens, dtype=dtype)'
  mutant u4-length 'length = output.shape[0] - 1 - (prompt - 1)' 'length = output.shape[0] - 1'
  mutant u5-prompt 'nll_sum(output.long()[None], prompt - 1)' 'nll_sum(output.long()[None], prompt)'
  mutant u6-group-mean 'return total / (len(w) * tokens)' 'return total / len(w)'
  mutant u7-ignores-saved 'saved = dict(saved or {})' 'saved = {}'
  mutant u8-trak-scale 'text_q / (texts.shape[1] - 1)}' 'text_q / texts.shape[1]}'
  mutant u9-trak-text-seed 'trak.projected_features(model, texts.long(), k, seed, 0)' 'trak.projected_features(model, texts.long(), k, seed + 1, 0)'
  mutant u10-s-matrix 'sjx = (probs * jx - probs * (probs * jx).sum(-1, keepdim=True)) * weight' 'sjx = (probs * jx) * weight'
  mutant u11-solved-order 'solved = torch.stack([saved[i] for i in range(len(author_windows))])' 'solved = torch.stack([saved[i] for i in reversed(range(len(author_windows)))])'
  export CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=16 CREDIT_CTX=32 PYTHONPATH=$HERE:$ROOT0_/code QUICK=1
  for f in $M/u*.py; do
    tried=$((tried + 1))
    if $PY $HERE/test_grad_rerun.py $f $ROOT0_/rerun/trak_original.py > $f.log 2>&1; then echo "NOT CAUGHT: $(basename $f)"
    else caught=$((caught + 1)); echo "caught: $(basename $f .py): $(grep -h "AssertionError" $f.log | tail -1 | cut -c1-120)"; fi
  done
else
  mutant e1-sample-seed 'small = sample_windows(data, names, args.windows, 8, torch.Generator().manual_seed(0))' 'small = sample_windows(data, names, args.windows, 8, torch.Generator().manual_seed(1))'
  mutant e2-trak-seeds 'parts[m] = trak_part(trak, models[m], wide, held, args.k, 100 + m)' 'parts[m] = trak_part(trak, models[m], wide, held, args.k, m)'
  mutant e3-tune-seed 'torch.Generator(device="cpu").manual_seed(777)' 'torch.Generator(device="cpu").manual_seed(778)'
  mutant e4-truth-seeds 'truth = total_credit(shapley(state["held_out"][finished].double().mean(0)))' 'truth = total_credit(shapley(state["held_out"][finished[:1]].double().mean(0)))'
  mutant e5-trak-full-seed 'trak_part(trak, full, wide, held, args.k, 0)' 'trak_part(trak, full, wide, held, args.k, 1)'
  mutant e6-text-columns 'return torch.stack([credit[:, owner == b].mean(1) for b in range(n)], 1).double()' 'return torch.stack([credit[:, owner == (b + 1) % n].mean(1) for b in range(n)], 1).double()'
  mutant e7-tune-steps 'batch = C.fine_tune(base, [(1 << n) - 1] * args.models, sampler, state["steps"], generator, "cpu")' 'batch = C.fine_tune(base, [(1 << n) - 1] * args.models, sampler, 6, generator, "cpu")'
  mutant e8-wide-sample 'wide = sample_windows(data, names, args.trak_windows, 32, torch.Generator().manual_seed(0))' 'wide = sample_windows(data, names, args.trak_windows, 33, torch.Generator().manual_seed(0))'
  mutant e9-loo-sign 'loo, loo_runs = total_credit((by_author[:, :1] - by_author[:, 1:]).mean(0)), len(runs)' 'loo, loo_runs = total_credit((by_author[:, 1:] - by_author[:, :1]).mean(0)), len(runs)'
  for f in $M/e*.py; do
    tried=$((tried + 1)); name=$(basename $f .py)
    if FAST=1 SKIP_OLD=$2 bash $HERE/test_grad_e2e.sh $M/gm-$name $f > $f.log 2>&1; then echo "NOT CAUGHT: $name"
    else caught=$((caught + 1)); echo "caught: $name: $(grep -h "^FAIL" $f.log | head -2 | cut -c1-150 | tr '\n' ';')"; fi
  done
fi
echo "planted faults caught: $caught of $tried"
