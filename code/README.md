# Crediting data authors: study code

Run in this order (PyTorch is the only requirement):

1. `python books.py books data.pt --split austen --order austen,dickens,trollope,shakespeare,whitman,twain,doyle` cleans the hand-downloaded Gutenberg books in `books/<author>/` (plus `books/base/`), splits Austen into two pseudo-authors, and puts the first-stage authors first. [BOOKS.md](BOOKS.md) lists every book to download.
2. `python coalitions.py data.pt run` trains the base model, generates the outputs to credit, and fine-tunes every coalition for 6 seeds, saving `run/utility.pt`. Add `--authors 8` for the 255-coalition first stage.
3. `credit.py` turns `utility.pt` into credit: exact Shapley, leave-one-out, Monte Carlo Shapley replayed at any budget, pay-by-volume, and the error measures (top-author agreement, credit ratio, misallocated fraction, pooling and splitting).

4. `python analyse.py data.pt run` prints the tables: each method's revenue shares and credit ratios against Shapley (with 95% intervals over seeds), misallocated fraction and top-author agreement (H1, H4), Monte Carlo Shapley's error by budget (H3), the overlap matrix from one-author models, the second utility (held-out text), and pooled versus split credit for the pseudo-authors. Text similarity is in `similarity.py`.

Influence functions are in `influence.py` (checked against retraining on logistic regression). LoGra is in `logra.py` (checked against retraining on softmax regression). Both run in `analyse.py` when `run/full.pt` exists. LoGra is also scored on real held-out text, because gradients of text the model generated itself average out to zero (see the note in `logra.py`).

Checks: `python test_credit.py`, `python test_books.py`, `python test_influence.py`, `python test_logra.py`, `python test_checks.py` and `python similarity.py`.

## Checks and held-out comparison (Nov 2, 2026)

- `python checks.py data.pt run`: does exact Shapley credit each output to the author whose text prompted it,
  and per-output vs revenue misallocation. Found that generated continuations carry almost no author signal
  (11% vs chance 8% with 12 authors), while held-out text does (100%).
- `python heldout.py data.pt run` then `python hypotheses.py data.pt run --held`: every method on held-out text
  (writes run/methods_held.pt and run/results_held.json). This is the report's main comparison.
- `python duplicate.py data.pt data_dup.pt --keep ... --copy doyle`: positive control with an exact copy of one
  author as a second player.
- Use `--at-once 16` for 12 authors on an 8 GB GPU; 32 stalled near the memory limit.
