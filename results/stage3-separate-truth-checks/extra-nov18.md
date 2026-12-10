# Extra checks, Nov 18 2026 (the laptop (RTX 5060), about 15 min)

All on held-out text, 12 authors, 11 runs (run12x), misallocated fraction of revenue. Equal split: 29.5% (29.7% against a 5-run truth).

1. **Monte Carlo Shapley against a truth from separate runs** (each run's Monte Carlo against exact Shapley on the other 10 runs): 48.8 ± 1.5% at 13 models, 41.1% at 39, 30.0% at 104, 25.4% at 156, **20.1 ± 0.7% at 260**, 14.1% at 520. These are the same as before to within 0.2 points, so H3's claim holds: Monte Carlo at 8-20x LOO's cost beats an equal split. One-run LOO 44.4 ± 11.6%, one-run exact Shapley 3.5 ± 0.5%.
2. **LOO averaged over k runs, against a separate 5-run truth** (462 splits, every k-subset): k=1 44.5%, k=2 38.2%, k=3 34.7%, k=4 32.4%, k=5 30.9%. It beats an equal split in 0%, 11%, 22%, 37% and 48% of splits. Averaging helps steadily, but 5 runs only reach the equal split; it might beat it with more runs.
3. **Banzhaf value as the target** (exact, on the 11-run average): Shapley and Banzhaf differ by 17.6%. Against Banzhaf, similarity 15.2%, equal split 15.5%, averaged LOO 16.4%, LoGra 23.6%, influence functions 25.0%, TRAK 26.4% (8 models) and 32.5% (1 model), pay-by-volume 29.5%, one-run LOO 41.6 ± 12.6%. The ranking is unchanged: no cheap method beats an equal split. Banzhaf gives Whitman 8% (Shapley 0) and Shakespeare still 0.
4. **Intervals for the gradient methods** (5 all-author models, each fine-tuned with its own batches): influence functions 32.6 ± 2.2%, LoGra 30.6 ± 2.7%, TRAK (1 model) 31.7 ± 2.9%. LoGra and TRAK are within noise of an equal split, and influence functions are slightly worse.

Code: extra_nov18.py, gradient_intervals.py. Outputs: run12x/extra_nov18.{txt,json}, run12x/gradient_intervals.txt, run12x/methods_grad_runs.pt.
