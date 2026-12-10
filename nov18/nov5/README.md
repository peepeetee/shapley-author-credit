This is the Nov 5, 2026 `trak.py`, kept at this path because `rerun/grad_rerun.py` (the 3M gradient-method run)
loads it from here by default (`--trak-file nov18/nov5/trak.py`) and logs its md5. `code/trak.py` is a later copy
with fixes for Apple's MPS backend (float64 moved to the CPU, MPS syncs); on CPU or CUDA the two give the same numbers.
