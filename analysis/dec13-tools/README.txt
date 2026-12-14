Helper scripts behind the Dec 11-13, 2026 comparison files in results/stage6-3M-main/mac/ and results/stage7-10M-check/. They change no files.
They import code/rerun/compare.py (default: this repository's rerun/; the last argument of the cross scripts
names another folder).

samecheck.py OLD NEW      two summary texts of one run folder that differ only in the number of fresh
                          leave-one-out runs: every line that does not depend on those runs must be identical
cross13.py  (7 files)     the block at the end of compare-mac-10M-loo50.txt (Dec 13, 2026); it first reproduces
                          15 known numbers and stops if one is off
cross10.py  (6 files)     the block at the end of compare-mac-10M.txt (Dec 11, 2026); it imports rerun/compare.py
extract.py                cuts a summary's text out of a saved report so that its md5 can be compared with the
                          md5 the Mac printed for its own file
numcheck.py PREFACE SOURCES...   lists the decimals of a preface that occur in none of the sources
truthcheck.py OLD NEW SEEDS   two summary texts of one run folder that differ only in the number of finished
                          seeds: every line that depends only on the fresh leave-one-out runs or on the data
                          must be identical, and NEW must say SEEDS seeds of 2047 coalitions. Written for the
                          step from two to three seeds; with two seeds summary.py prints one number in the row
                          "exact Shapley, one seed", so with SEEDS = 2 its last rule fails
cross3s.py  (7 files)     the block at the end of compare-mac-3seeds.txt (Dec 13, 2026): each seed's own table
                          derived from the printed ones; it first reproduces 28 known numbers and prints nothing
                          new if one is off
moved.py OLD NEW          how far each printed number moved between two summary texts with the same lines
