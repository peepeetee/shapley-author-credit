# Overnight runs, Nov 5 2026 (the laptop (RTX 5060), 04:57 to 12:20 UTC)

All numbers are held-out text, misallocated fraction against exact Shapley unless stated. The report text was **not** edited.

## What ran

| Item | What | Time | Files |
|---|---|---|---|
| (a) | Netting rule: `hypotheses.py --netting per-text` (each text gets equal revenue, negative credit clipped per text) and `clip-sum` (clip per text, then sum) for run12, run8b, rundup, run8c, run12x | seconds each | `*/results_held*_per-text.json`, `*/analysis_held*_per-text.txt` |
| (b) | `bootstrap.py`: 2,000 resamples of runs, plus a **split-runs** check (methods computed on half the runs, truth on the other half, so averaged LOO shares no runs with the truth) | under a minute | `*/bootstrap_held_*.json`, `*/bootstrap_*.txt` |
| (c) | run8c: 8-author stage with an independently trained base model (base seed 1) and its own fine-tuning batches (seed offset 100), 6 runs | 43 min | `run8c/` |
| (d) | run12x: run12 plus 5 more 12-author training runs (11 in all). A 6th would have ended after the cutoff, so it was not started | 6.6 h (the game shared the GPU for part of it) | `run12x/` |
| (e) | `trak.py`: TRAK with 1024-dim random projections, on the all-author model and on an 8-model ensemble. Checked against retraining on logistic regression (`test_trak.py`: r = 0.98, signs agree 81%) | 1 min (1 model), 8 to 24 min (8 models) | `*/methods_trak.pt`, `*/results_held_trak_*.json` |

Code changes: `coalitions.py` gained `--base-seed` and `--seed-offset` (defaults reproduce the old runs). `hypotheses.py` gained `--netting`, `--extra` and `--out`, and with no new flags it reproduces `run12/results_held.json` exactly. `figures.py` now labels averaged LOO with the real number of runs. New files: `bootstrap.py`, `trak.py`, `test_trak.py`, `queue_nov5.py`, `finalize_nov5.sh`. Figures for every run and netting rule are in `figures_nov5/<run>-<netting>/`.

## Main numbers

| Method | Report (6 runs) | 11 runs | 11 runs, split runs (5 vs 5) | Per-text netting, 11 runs | 8-author replication (run8c) vs run8b |
|---|---|---|---|---|---|
| exact Shapley, one run | 3.2 ± 0.5 | 3.1 ± 0.4 | 2.1 (5-run truth vs other 5) | 2.0 | 3.8 vs 4.2 |
| LOO, runs averaged | 25 | 27.5 | **30.9** (19 to 46) | 8.7 | 20.4 vs 12.3 |
| text similarity | 29 | 28.8 | 29.0 | **8.2** | 28.1 vs 26.9 |
| LoGra | 30 | 29.3 | 29.5 | 14.2 | 32.3 vs 31.5 |
| equal split | 30 | 29.5 | 29.7 | **8.4** | 28.8 vs 27.6 |
| influence functions | 31 | 30.2 | 30.4 | 15.3 | 30.6 vs 37.5 |
| TRAK, 8 models | (none) | 31.3 | 31.4 | 14.2 | 35.0 vs 35.6 |
| TRAK, 1 model | (none) | 32.6 | 32.8 | 18.1 | 32.1 vs 36.9 |
| pay-by-volume | 35 | 35.2 | 35.4 | 18.3 | 43.6 vs 43.6 |
| LOO, one run | 42 ± 19 | 44 ± 12 | 44.5 | 17.0 ± 3.1 | 41.6 vs 31.7 |
| random split | 45 | 45 | | 36.2 | |

Other measures, 11 runs (report value in brackets): Monte Carlo at 13 models 48.8 ± 1.5 (48 ± 3); beats one-run LOO on average from 39 models (39); at 260 models 20.0 ± 0.7 (20 ± 1); matches averaged LOO between 104 and 156 models (156). LOO credit ratios: distinct styles 3.58 ± 1.42 (3.4 ± 1.2), Austen halves 0.97 ± 0.35 (0.85 ± 0.59), Victorian 0.91 ± 0.27 (0.82 ± 0.34), Brontës 0.65 ± 0.31 (0.83 ± 0.44). Pooling the Austen halves: +1.8 ± 0.6 points (+1.8 ± 1.2). Truth's run-to-run movement in the bootstrap: 0.9 points (report: about 1.4). Shakespeare and Whitman still get 0 Shapley share under the report's netting, in every bootstrap resample.

## Findings that matter for the report

1. **Averaged LOO's lead over an equal split does not survive separating its runs from the truth's.** On 11 runs, LOO averaged over 5 runs and scored against a truth from the other 5 misallocates 30.9% (95% range over splits 19 to 46%), the same as an equal split's 29.7%, and beats it in only 48% of splits. The 8-author replication also gives 20% rather than run8b's 12%. The report already says six-run LOO "is favoured" because it shares runs with the truth. This result says most of its 25% comes from that. Sentences affected: the abstract ("averaged over six runs it was the best cheap method (25%)"), H1 paragraph ("from the 6-run average, 25%"), H3 ("Six-run LOO (78 models) reached 25%... matched only at 156"), and the Discussion ("25% error for the best cheaper method").
2. **The netting rule changes the ranking.** With per-text clipping, Shakespeare's Shapley share goes from 0 to 9.2%, Whitman's from 0 to 6.6%, and the truth is close to an equal split (8.4% apart). Text similarity (8.2%) and averaged LOO (8.7%) are the best methods, and the gradient methods, TRAK and one-run LOO (14 to 18%) are worse than an equal split. Monte Carlo needs 78 models to beat one-run LOO. The H4 claim "no gradient or similarity method beats an equal split" holds under both rules. The Shakespeare and pay-by-volume explanation depends on the report's netting rule and would need a sentence saying so (open decision 3).
3. **TRAK fills the gap named in Limitations.** At 31% (8-model ensemble) or 33% (1 model), it does no better than an equal split, like the other gradient methods. It names a text's own author top for 5 of 12 texts (8 models) and 7 of 12 (1 model). The Limitations sentence "no TRAK baseline" and the H2/H4 lists of methods would change.
4. **The 8-author replication with an independent base model mostly agrees.** Equal split, similarity, LoGra and pay-by-volume move by about 1 point. Influence functions improve (31% vs 38%). LOO credit ratios are noisy in both: distinct styles 1.07 ± 0.79 (run8b 1.35 ± 0.62), Victorian 0.76 ± 0.46 (0.74 ± 0.36). Pooling is +3.7 ± 0.7 points (run8b +2.4 ± 1.4). The Limitations sentence "the 8-author stage is not an independent replication" can now be dropped or changed.
5. **More runs change little else.** The 11-run numbers stay within about 2.5 points of the report's, and the intervals narrow. The truth's uncertainty bound becomes about 3.1/√10 ≈ 1.0 point.

Suggested decision: use the split-runs number for averaged LOO, or say plainly that its 25% cannot be told apart from an equal split once its runs are kept apart from the truth's. Report per-text netting as a robustness check in one sentence. Both need your OK before the report text changes.
