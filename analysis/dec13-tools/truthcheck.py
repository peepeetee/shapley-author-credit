"""Two summary texts of one run folder that differ only in the number of finished seeds (the truth changed, the
fresh leave-one-out runs did not): every line that depends only on the fresh runs or on the data must be
identical, in the same order.   Usage: python truthcheck.py OLD NEW SEEDS   (exit code 1 if not)

Protected (must be identical): "leave-one-out shares:" and "pay-by-volume shares:" of every section, the credit
tables headed "leave-one-out, N fresh runs averaged" (header, column line, one row per author), and in the
"top-credited author" lines the part from "one fresh leave-one-out run" on.
Also checked in NEW: the first line says seeds finished [0..SEEDS-1] with 2047 coalitions each, and every row
"exact Shapley, one seed" carries SEEDS numbers."""
import re, sys

def protected(path):
    lines = open(path, encoding="utf-8").read().split("\n")
    n_auth = int(re.search(r": (\d+) authors,", lines[0]).group(1))
    out, take = [], 0
    for l in lines:
        if take:
            out.append(l); take -= 1
            continue
        if l.startswith("leave-one-out shares:") or l.startswith("pay-by-volume shares:"):
            out.append(l)
        elif re.match(r"  leave-one-out, \d+ fresh runs averaged$", l):
            out.append(l); take = 1 + n_auth
        elif l.startswith("top-credited author"):
            cut = l.split(", one fresh leave-one-out run")
            assert len(cut) == 2, "top-credited line has an unexpected form"
            out.append("TOP one fresh leave-one-out run" + cut[1])
    return out, lines

old, _ = protected(sys.argv[1]); new, lines = protected(sys.argv[2]); seeds = int(sys.argv[3])
ok = True
print("protected lines: %d and %d" % (len(old), len(new)))
if len(old) != len(new) or old != new:
    ok = False
    for i, (x, y) in enumerate(zip(old, new)):
        if x != y:
            print("DIFFERS at protected line %d:\n  old: %s\n  new: %s" % (i, x, y)); break
want = "seeds finished %s, coalitions done per seed %s," % (list(range(seeds)), [2047] * seeds)
if want not in lines[0]:
    ok = False; print("first line does not say: " + want)
rows = [l for l in lines if l.startswith("  exact Shapley, one seed")]
counts = [len(re.findall(r"\d\.\d+", l.split("(")[0])) for l in rows]
if len(rows) != 3 or any(c != seeds for c in counts):
    ok = False; print("rows 'exact Shapley, one seed': %d, numbers in each: %s (wanted 3 rows of %d)" % (len(rows), counts, seeds))
print("PASS: fresh-run and data lines identical; %d seeds of 2047 coalitions; %d numbers in each 'exact Shapley, one seed' row" % (seeds, seeds) if ok else "FAIL")
sys.exit(0 if ok else 1)
