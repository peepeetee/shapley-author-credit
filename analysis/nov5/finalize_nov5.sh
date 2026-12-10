#!/bin/bash
# After queue_nov5.py: analyse run12x (6 + extra training runs) and draw every figure set.
# Historical script: run it from a folder that holds code/*.py, data.pt and the run folders.
MPL=${MPL:-python3}  # a Python with matplotlib
cp run12/methods_trak.pt run12x/methods_trak.pt
for n in total per-text clip-sum; do
  python hypotheses.py data.pt run12x --held --netting $n --extra methods_trak.pt --out results_held_trak_$n.json > run12x/analysis_held_trak_$n.txt
  python bootstrap.py data.pt run12x --netting $n --extra methods_trak.pt > run12x/bootstrap_$n.txt
done
for r in run12 run12x run8b run8c; do
  for n in total per-text; do
    $MPL figures.py $r/results_held_trak_$n.json figures_nov5/$r-$n > /dev/null
  done
done
$MPL figures.py rundup/results_held_per-text.json figures_nov5/rundup-per-text > /dev/null
echo finalize done
