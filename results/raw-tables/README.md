# Raw tables from the laptop runs

The files every table in `results/` is computed from, copied from the laptop (RTX 5060) that ran them. Model weights
(`base.pt`, `full.pt`) are left out. Load any file with `torch.load(path)`.

## `0.8M-12-and-8-authors/` (earlier study, 0.8M model, 64 context; `code/`)

| Run | What |
|---|---|
| `run12/` | 12 authors, 6 seeds, 4,095 coalitions each |
| `run12x/` | run12 plus 5 more seeds (11 in all), and the 200 fresh LOO runs: the main 12-author run |
| `run8/` | first 8-author run |
| `run8b/` | 8 authors, 6 seeds, same base model as run12; 100 fresh LOO runs |
| `run8c/` | 8 authors with an independent base model (`--base-seed 1 --seed-offset 100`); 100 fresh LOO runs |
| `rundup/` | positive control: an exact copy of Doyle as a second player; 100 fresh LOO runs |

Files in each run folder (not every run has all of them):

| File | What |
|---|---|
| `utility.pt` | `utility[seed, coalition, text]`: each coalition model's log-likelihood gain on each generated text; `held_out[seed, coalition, author]`: gain on each author's held-out text; `authors`, `steps` |
| `outputs.pt` | the generated texts (character ids; the first characters are the prompt from an author's held-out text) and each text's prompt author |
| `loo_runs.pt`, `loo_runs.json`, `loo_runs_100.txt` / `loo_runs_200.txt` | fresh leave-one-out runs (`code/loo_runs.py`), and their printed summary |
| `methods_held.pt` | credit[author, text] from each cheap method on held-out text (`code/heldout.py`) |
| `methods_trak.pt` | TRAK credit, 8-model ensemble (`code/trak.py`) |
| `methods_grad_runs.pt` | gradient methods over several models (`code/gradient_intervals.py`) |
| `methods.pt` | the in-sample method credits (`code/checks.py`, `code/hypotheses.py` without `--held`). Re-saved with `clone()`: the laptop's copy held the whole underlying storage (220 MB); the tensors are identical. |
| `coalitions.log`, `trak.log` | run logs |

The `.txt`/`.json` tables these produce are in `results/stage2-more-runs-and-trak/` and the stage 3 and 4 folders.
For example, with `data.pt` built by step 2 of the main README:

```
export PYTHONPATH=code
python code/hypotheses.py data.pt results/raw-tables/0.8M-12-and-8-authors/run12x --held --extra methods_trak.pt --out results_held_trak_total.json
```

## `laptop-11-authors/` (11 authors, Austen whole; `rerun/`)

| Run | What |
|---|---|
| `3M-ctx256-11a-laptop/` | the laptop's independent 2.76M / 256-context run (own base model), seed 0, 50 fresh LOO runs |
| `0.8M-ctx64-11a-laptop/` | the 0.8M / 64-context baseline on the same 11 authors, seeds 0 and 1, 50 fresh LOO runs |

Each holds `utility.pt`, `loo_runs.pt`, `outputs.pt`, `summary.json` and the run's `log.txt`. To recompute the
summaries in `results/stage6-3M-main/laptop/` (with `data11.pt` from step 2):

```
export PYTHONPATH=code CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=192 CREDIT_CTX=256
python rerun/summary.py data11.pt results/raw-tables/laptop-11-authors/3M-ctx256-11a-laptop
```

(`summary.py` rewrites `summary.json` in the folder.) Checked before release: this reproduces
`laptop-summary-seed0.txt` line for line, and `dump_truth_nov26.py` on these run folders reproduces
`truth_nov26.json` exactly.
