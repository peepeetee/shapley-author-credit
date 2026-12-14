"""Two summary texts of one run folder that differ only in the number of fresh leave-one-out runs:
every line that does not depend on those runs must be identical, in the same order.
Usage: python samecheck.py OLD NEW     (exit code 1 and the first differences if not)

Lines that may differ (they depend on the fresh leave-one-out runs):
  the first line (it states the number of runs), "leave-one-out shares:", the rows "leave-one-out, N fresh runs",
  the credit table headed "leave-one-out, N fresh runs averaged" (header + column line + one row per author),
  and in the "top-credited author" line only the parts after "one fresh leave-one-out run".
Everything else is protected: exact Shapley shares, pay-by-volume shares, equal split, pay-by-volume,
"leave-one-out, one seed" (it comes from the coalition table), every Monte Carlo row, the exact Shapley credit
tables, the section headers and the window-by-window line."""
import re, sys

def protected(path):
    lines = open(path, encoding="utf-8").read().split("\n")
    out, n_auth, skip = [], None, 0
    m = re.search(r": (\d+) authors,", lines[0])
    n_auth = int(m.group(1))
    head = re.sub(r", \d+ fresh leave-one-out runs$", "", lines[0])
    assert head != lines[0], "first line does not end with the run count"
    out.append("HEAD " + head)
    for l in lines[1:]:
        if skip:
            skip -= 1
            continue
        if l.startswith("leave-one-out shares:"):
            continue
        if re.match(r"  leave-one-out, +\d+ fresh runs  ", l):
            continue
        if re.match(r"  leave-one-out, \d+ fresh runs averaged$", l):
            skip = 1 + n_auth           # the column line and one row per author
            continue
        if l.startswith("top-credited author"):
            cut = l.split(", one fresh leave-one-out run")
            assert len(cut) == 2, "top-credited line has an unexpected form"
            out.append("TOP " + cut[0])
            continue
        out.append(l)
    return out

a, b = protected(sys.argv[1]), protected(sys.argv[2])
bad = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
print("protected lines: %d and %d" % (len(a), len(b)))
if len(a) != len(b) or bad:
    for i, x, y in bad[:5]:
        print("DIFFERS at protected line %d:\n  old: %s\n  new: %s" % (i, x, y))
    print("FAIL")
    sys.exit(1)
print("PASS: every line that does not depend on the fresh leave-one-out runs is identical")
