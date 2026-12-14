# shapley-author-credit

Code and result tables for the course project **"How is it possible to credit data authors in generative AI?"**
(ECE 750 T45, University of Waterloo, Fall 2026). Repository: https://github.com/peepeetee/shapley-author-credit

## What the study does

Small character-level GPT models are fine-tuned on public-domain books from Project Gutenberg, one "author" per
group of books. For every coalition (subset) of authors, a model is fine-tuned from a shared base model, and the
gain in log-likelihood on each author's held-out text is recorded. That table gives **exact Shapley credit** for
every author, which is then used as the truth to grade cheaper crediting methods:

- leave-one-out (one run, and averaged over many fresh runs),
- Monte Carlo Shapley at a given budget of trained models,
- pay-by-volume and the equal split,
- text similarity (character-trigram TF-IDF),
- gradient methods: influence functions, LoGra and TRAK.

The main measure is the **misallocated fraction**: the share of revenue a method pays to the wrong authors,
compared with exact Shapley.

Two settings are in the report:

| Setting | Model | Context | Authors | Coalitions | Code |
|---|---|---|---|---|---|
| Main result (Dec 2026) | 2.76M parameters (6 layers, 6 heads, width 192) | 256 characters | 11 (Austen whole) | 2,047 per seed | `rerun/` |
| Earlier study (Nov 2026) | 0.8M parameters (4 layers, 4 heads, width 128) | 64 characters | 12 (Austen split in two halves) | 4,095 per seed | `code/` |

## Layout

```
code/       the study's modules: data (books.py), model (model.py), coalition runs (coalitions.py),
            credit methods (credit.py, similarity.py, influence.py, logra.py, trak.py), analysis scripts,
            and the checks (test_*.py). BOOKS.md lists every Gutenberg book used.
rerun/      the 2.76M / 256-context runs: rerun.py, loo_rerun.py, summary.py, grad_rerun.py, compare.py,
            the queue scripts run_rerun.sh / run_more.sh, and their checks (test_*.py, test_*.sh).
            trak_original.py is the TRAK file grad_rerun.py ran with; code/trak.py is a later copy with fixes
            for Apple's MPS backend that gives the same numbers on CPU and CUDA. (The 3M run's log names this
            file by its old path; only grad_rerun.py's default --trak-file was changed when it moved.)
pilot/      the author-signal test: does generated text carry the author of its prompt? (signal_test.py)
analysis/   scripts behind specific report numbers and figures (stage2-queue/, stage4-loo-analysis/, figures-3M/),
            timing benchmarks
results/    the small tables behind the report's numbers (see "Results in this repository" below)
```

Nothing here contains model weights or the books' text, which are rebuilt by the commands below. The only text
from the (public-domain) books is the short prompts inside the `outputs.pt` files in `results/raw-tables/`.

## Requirements

- Python 3.10 or newer and PyTorch 2.3 or newer (`torch.nn.attention.sdpa_kernel` is used). That is all the
  study code needs.
- matplotlib for the figure scripts, numpy for `analysis/stage4-loo-analysis/loo_exact_nov26.py`.

```
pip install -r requirements.txt
```

All commands below run from the repository root. The modules in `code/` import each other by name, so put that
folder on the path: `export PYTHONPATH=code` (on Windows `set PYTHONPATH=code`).
The model size comes from environment variables (`CREDIT_LAYERS`, `CREDIT_HEADS`, `CREDIT_DIM`, `CREDIT_CTX`).
Unset, they give the 0.8M / 64-context model.

## Step 0: check the code

Each method has a check that can fail (it compares against retraining or a known answer):

```
python code/test_credit.py       # exact Shapley, leave-one-out, Monte Carlo, shares, misallocation
python code/test_books.py        # cleaning and splitting of Gutenberg files
python code/test_checks.py
python code/test_influence.py    # influence functions vs retraining on logistic regression
python code/test_logra.py        # LoGra vs retraining on softmax regression
python code/test_trak.py         # TRAK vs retraining
python code/similarity.py        # text-similarity self-check
python rerun/test_grad_rerun.py rerun/grad_rerun.py rerun/trak_original.py   # grad_rerun.py's pieces against the code/ methods
```

`rerun/test_rerun.sh`, `rerun/test_grad_e2e.sh`, `rerun/test_more.sh` and `rerun/test_mutants.sh` run the whole
3M pipeline on a tiny model and plant faults to make sure the checks catch them. They need `data11.pt` from
step 2 (`DATA=/path/to/data11.pt bash rerun/test_rerun.sh`). `test_grad_e2e.sh` and `test_more.sh` also need a
finished tiny run folder (`SRC=...` / `FIXTURE=...`, made with the tiny settings inside `test_rerun.sh`).

All of step 0 and `test_rerun.sh` passed on a clean copy of this repository (CPU, PyTorch 2.15) before release,
and both pipelines below ran end to end on a tiny model and synthetic books.

## Step 1: download the books

Follow [code/BOOKS.md](code/BOOKS.md): 20 books by the 12 authors into `books/<author>/`, and 21 books by other
authors into `books/base/` for the base model. Every book was checked as public domain on its Gutenberg page.
Download by hand (Plain Text UTF-8) and respect Project Gutenberg's robot policy; do not script bulk downloads
from gutenberg.org.

## Step 2: build the data files

```
# 11 authors, Austen whole: the main result
python code/books.py books data11.pt --order austen,dickens,trollope,shakespeare,whitman,twain,doyle
# 12 authors, Austen split into two pseudo-authors: the earlier study
python code/books.py books data.pt --split austen --order austen,dickens,trollope,shakespeare,whitman,twain,doyle
```

`books.py` strips the Gutenberg headers, maps text to a 96-character alphabet and holds out each author's last 10%.
It prints each author's size. Books re-downloaded at a later date can differ by a few characters, which changes
nothing visible in the results.

## Step 3: the main result (2.76M model, 256 context, 11 authors)

```
export PYTHONPATH=code CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=192 CREDIT_CTX=256

# one seed: trains the 20,000-step base model and the all-author model, then all 2,047 coalitions
python rerun/rerun.py data11.pt runs/3M --sets 32+32@0.7,128+128@0.7 --seeds 1 --at-once 12 --device cuda
# 50 fresh leave-one-out runs (each: the all-author model and the 11 leave-one-out models, new batches)
python rerun/loo_rerun.py data11.pt runs/3M --runs 50 --device cuda
# every table: shares, misallocated fraction per method, Monte Carlo by budget, credit tables (also summary.json)
python rerun/summary.py data11.pt runs/3M > runs/3M/summary-seed0.txt
# the second seed (same base model, new batches), then the two-seed tables
python rerun/rerun.py data11.pt runs/3M --sets 32+32@0.7,128+128@0.7 --seeds 2 --at-once 12 --device cuda
python rerun/summary.py data11.pt runs/3M > runs/3M/summary-2seeds.txt
```

Use `--device mps` on Apple silicon, `cpu` otherwise (slow). Every step saves after each chunk and the same
command resumes after a stop. `rerun/run_rerun.sh` runs the whole queue (3M seed 0, LOO runs, seed 1, and the
0.8M / 64-context baseline on the same 11 authors) with three tries per step:
`DEVICE=cuda PY=python3 bash rerun/run_rerun.sh`.

Gradient and similarity methods on the same run (CPU only; influence functions take hours):

```
python rerun/grad_rerun.py data11.pt runs/3M --threads 6 --models 8 --if-models 4
python rerun/grad_rerun.py data11.pt runs/3M --print > runs/3M/grad-summary.txt   # the table, from what is saved
```

Report numbers side by side with a rerun, and figures:

```
python rerun/compare.py 3M=runs/3M/summary.json
python analysis/figures-3M/figures_3m.py runs/3M/summary-2seeds.txt figures-3m/
```

## Step 4: the earlier study (0.8M model, 64 context, 12 authors)

```
export PYTHONPATH=code     # CREDIT_* unset: the 0.8M / 64-context model
python code/coalitions.py data.pt run12x --base-steps 10000 --temperature 0.7 --at-once 16   # 6 seeds, 4,095 coalitions each
python code/coalitions.py data.pt run12x --base-steps 10000 --temperature 0.7 --at-once 16 --seeds 11   # 5 more seeds (resumes)
python code/heldout.py data.pt run12x                 # similarity, influence functions, LoGra on held-out text
python code/trak.py data.pt run12x                    # TRAK, 8-model ensemble: run12x/methods_trak.pt
python code/hypotheses.py data.pt run12x --held --extra methods_trak.pt --out results_held_trak_total.json
python code/bootstrap.py data.pt run12x --extra methods_trak.pt
python code/figures.py run12x/results_held_trak_total.json figures/   # Figure 1 left (methods) and Figure 2 (shares)
python code/checks.py data.pt run12x                  # does Shapley credit each text to its own author?
python code/extra_nov18.py data.pt run12x             # Monte Carlo vs a separate truth; Banzhaf target (needs 10+ runs)
python code/gradient_intervals.py data.pt run12x --models 5
python code/loo_runs.py data.pt run12x --runs 200     # fresh leave-one-out runs: run12x/loo_runs.pt
python analysis/stage4-loo-analysis/loo_exact_nov26.py run12x/loo_runs.pt run12x/results_held_trak_total.json
python analysis/stage4-loo-analysis/effort_figure_v2.py run12x/results_held_trak_total.json loo_curve.json figures/   # Figure 1 right
```

The positive control (an exact copy of Doyle as a second player):

```
python code/duplicate.py data.pt data_dup.pt --keep austen_a,dickens,trollope,shakespeare,whitman,twain,doyle --copy doyle
python code/coalitions.py data_dup.pt rundup --base-steps 10000 --temperature 0.7
```

`analysis/stage2-queue/queue_nov5.py` and `finalize_nov5.sh` are the overnight queue that produced run8c and run12x; they
are kept as a record of the exact options. The 8-author runs use `--authors 8`.

`analysis/stage4-loo-analysis/loo_analysis_nov26.py` and `floor_analysis_nov27.py` read `truth_nov26.json` (exact
Shapley credit per text for run12x, rundup, run8b and run8c), written by `analysis/stage4-loo-analysis/dump_truth_nov26.py`
(run it from the folder that holds the run folders). The file itself is in `results/stage4-200-loo-runs/`.

## Step 5: the author-signal test

```
PY=python3 zsh pilot/run_pilot.sh        # five stages: 0.8M/64, 0.8M/256, 3M/256, 10M/256, 3M/256 with 2,000 steps
python pilot/signal_table.py pilot > summary-table.txt
```

The 3M stages reuse `runs/3M-ctx256-11a/base.pt` and `full.pt`; point `R3` in the script at your own run.

## Hardware and time

| Machine | Model | Per fine-tuned model | Per seed |
|---|---|---|---|
| Laptop, RTX 5060 (8 GB) | 0.8M / 64 ctx, 12 authors | about 0.7 s (batched) | about 50 min |
| MacBook Pro, M1 Max (MPS) | 2.76M / 256 ctx, 11 authors | 13.8 s (12 at once) | 7.9 h |
| MacBook Pro, M1 Max (MPS) | 10.8M / 256 ctx, 11 authors | 29.5 s (8 at once) | about 17 h |
| MacBook Pro, M1 Max (6 CPU threads) | 2.76M, gradient methods | TRAK about 20 min per model; influence functions about 14 min per author | |

The 50 fresh leave-one-out runs at 2.76M take about 2.3 h on the Mac. On an 8 GB GPU use `--at-once 16` or fewer
for the 12-author runs.

## Results in this repository

All small text and JSON tables, one folder per stage of the study in the order it was done; each file names the run
it came from.

| Folder | What | Report |
|---|---|---|
| `results/stage1-8-and-12-authors/` | the Nov 2 runs: 8 and 12 authors, held-out analysis, checks, positive control | Results, Appendix B |
| `results/stage2-more-runs-and-trak/` | per-run results and bootstrap tables for run12, run12x, run8b, run8c, rundup | Figures 1-2, Appendix A |
| `results/stage3-separate-truth-checks/` | Monte Carlo vs a separate truth, Banzhaf target, gradient-method intervals, first 20 LOO runs | Results, Appendix C |
| `results/stage4-200-loo-runs/` | the 200 fresh LOO runs: analysis, exact subset scoring, floor analysis, Figure 1 right curve | Results, Appendix C |
| `results/stage5-author-signal-test/` | the author-signal test, all stages | Appendix B |
| `results/stage6-3M-main/mac/` | 2.76M main run on the Mac: seed 0 summary (+ JSON), run logs, first gradient-method table; the two-seed and three-seed tables (`mac-summary-2seeds.txt`, `mac-summary-3seeds.txt`, the report's final numbers) with their comparisons (`compare-mac-*.txt`) and gradient-method tables (`mac-grad-2seeds-final.txt`, `mac-grad-3seeds.txt`); the Mac's 0.8M / 64-context baseline on the same 11 authors (`mac-0.8M-summary.txt`, `compare-mac-0.8M.txt`) | Results, Appendix D |
| `results/stage6-3M-main/laptop/` | an independent 2.76M run with its own base model (seed 0), and 0.8M baseline tables | Appendix D, Table 1 |
| `results/stage7-10M-check/` | the 10.8M check on the Mac, one seed: with 20 and with 50 fresh LOO runs, and its comparison with 3M | Results (robustness), Appendix C |
| `results/raw-tables/` | the raw tables the laptop runs saved (`utility.pt`, `loo_runs.pt`, `outputs.pt`, method credits), so every table above can be recomputed without training; see its README | Appendices B-D |

The helper scripts behind the Dec 11-13 comparison files are in `analysis/dec13-tools/` (see its README.txt). `rerun/run_dec13.sh` is the queue that ran the extra Mac runs (more 10M LOO runs, a third 3M seed, a second base model, a second 10M seed); `rerun/test_dec13.sh` and `rerun/test_dec13_mutants.sh` test it on a tiny model.

## Larger files (GitHub Release)

These are too large for the repository or are model weights. They live on the machines that made them and are
meant for a GitHub Release (or Zenodo) on this repository:

| File | Size | Where it is now |
|---|---|---|
| `runs/3M-ctx256-11a-v2/utility.pt` (every coalition's gain, per seed and text) | about 20 MB | Mac |
| `runs/3M-ctx256-11a-v2/loo_runs.pt` (50 fresh LOO runs) | about 3 MB | Mac |
| `runs/3M-ctx256-11a-v2/outputs.pt`, `methods_held.pt`, `methods_grad_runs.pt` | about 1 MB | Mac |
| `runs/3M-ctx256-11a-v2/base.pt`, `full.pt` (2.76M base and all-author weights, optional) | 11 MB each | Mac |
| `runs/0.8M-ctx64-11a-v2/utility.pt`, `loo_runs.pt` | a few MB | Mac (written Dec 10) |

The laptop's tables (the 0.8M 12- and 8-author runs and the laptop's 2.76M and 0.8M 11-author runs) are already in
`results/raw-tables/`; their model weights are not shared. With `utility.pt` and `loo_runs.pt` in a run folder, `rerun/summary.py` (or `code/hypotheses.py` for the 12-author
runs) rebuilds every table without any training. `data11.pt` / `data.pt` are not shared because they contain the
book text; build them with step 2.

## License

Code: MIT (see `LICENSE`). Result tables: CC BY 4.0. The books are public domain in the USA and are not
redistributed here; see Project Gutenberg's terms.

## AI-tool use

Much of this code was written with an AI assistant (Claude) under the author's direction; every method has a check
against retraining or a known answer (step 0), and the report's "Supporting Materials and AI-Tool Use" section
describes how it was used.
