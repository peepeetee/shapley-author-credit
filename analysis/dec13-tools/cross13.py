"""The Mac's 10M summary with 50 fresh leave-one-out runs (Dec 13, 2026) beside the 20-run one and the 3M and 0.8M
summaries. Everything here is computed from what summary.py prints for held-out text: the two credit tables (row
sums, matched by author name, one decimal in 0.001 nats per character) and the rows "leave-one-out, N fresh runs".
It uses compare.py's own load, shares and misallocated, and changes no files.

    python cross13.py MAC_10M_50 MAC_10M_20 MAC_3M_SEED0 MAC_3M_2SEEDS MAC_08M LAPTOP_3M LAPTOP_08M [COMPARE_DIR]

It first reproduces numbers that are already known (printed by a summary, by compare.py or in an earlier
comparison file) and stops with exit code 1 if one of them is off by more than 0.0015 (one unit in the third
decimal: the tables carry one decimal), so a wrong file or a wrong column is caught before a new number is shown.

"The 30 new runs alone" is derived, not printed by any run: loo_rerun.py adds runs to the ones already in
loo_runs.pt and summary.py averages all of them, so new = (50 * table50 - 20 * table20) / 30, cell by cell. The
band behind it redraws every printed cell within its rounding (+-0.05) 2,000 times."""
import random
import os, sys

sys.path.insert(0, sys.argv[8] if len(sys.argv) > 8 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "rerun"))
import compare as C

def held(path):
    data, _ = C.load(path)
    r = [x for x in data["results"] if x["utility"] == "held-out text"][0]
    return data["authors"], r

def tot(path):
    names, r = held(path)
    ex, lo = r["shapley_credit_by_text_author"], r["loo_fresh_runs"]["credit_by_text_author"]
    assert len(ex) == len(names) and len(lo) == len(names), "a credit table is incomplete in " + path
    exact = {a: sum(row) for a, row in zip(names, ex)}
    loo = {a: sum(row) for a, row in zip(names, lo)}
    own_e = {a: ex[i][i] for i, a in enumerate(names)}
    own_l = {a: lo[i][i] for i, a in enumerate(names)}
    return names, exact, loo, own_e, own_l

paths = sys.argv[1:8]
T = [tot(p) for p in paths]
R = [held(p)[1] for p in paths]
(xn, xe, xl, xoe, xol), (yn, ye, yl, yoe, yol), (sn, se, sl, soe, sol), (mn, me, ml, moe, mol), (m8n, m8e, m8l, m8oe, m8ol), (l3n, l3e, l3l, l3oe, l3ol), (l8n, l8e, l8l, l8oe, l8ol) = T
assert all(sorted(t[0]) == sorted(xn) for t in T), "author sets differ"
assert R[0]["loo_fresh_runs"]["runs"] == 50 and R[1]["loo_fresh_runs"]["runs"] == 20, "the first two files must be the 50-run and the 20-run 10M summaries"
assert xe == ye and xoe == yoe, "the two 10M files do not print the same exact Shapley table"
names = sorted(xn)
v = lambda d: [d[a] for a in names]
mis = C.misallocated
eq = [1.0] * len(names)
swap_lo = lambda e_, l_, oe_, ol_: [ol_[a] + (e_[a] - oe_[a]) for a in names]     # leave-one-out own + Shapley other
swap_sh = lambda e_, l_, oe_, ol_: [oe_[a] + (l_[a] - ol_[a]) for a in names]     # Shapley own + leave-one-out other

# the 30 new runs alone, from the two printed leave-one-out tables
def table(path):
    n_, r = held(path)
    return n_, r["loo_fresh_runs"]["credit_by_text_author"]
n50, t50 = table(paths[0]); n20, t20 = table(paths[1])
assert n50 == n20
def new30(a50, a20):
    return [[(50 * p - 20 * q) / 30 for p, q in zip(r50, r20)] for r50, r20 in zip(a50, a20)]
def rowsum(tb, order):
    d = {a: sum(row) for a, row in zip(order, tb)}
    return [d[a] for a in names]
def own(tb, order):
    d = {a: tb[i][i] for i, a in enumerate(order)}
    return [d[a] for a in names]
t30 = new30(t50, t20)
nl = dict(zip(names, rowsum(t30, n50)))
rng = random.Random(13)
def jitter(tb):
    return [[c + rng.uniform(-0.00005, 0.00005) for c in row] for row in tb]
band = sorted(mis(rowsum(new30(jitter(t50), jitter(t20)), n50), v(xe)) for _ in range(2000))
band20 = sorted(mis(rowsum(new30(jitter(t50), jitter(t20)), n50), rowsum(jitter(t20), n20)) for _ in range(2000))

checks = [
    ("0.102 before", "Mac 3M exact Shapley (2 seeds) against laptop 3M", 0.102, mis(v(me), v(l3e))),
    ("0.129 before", "averaged leave-one-out at 3M on the two machines", 0.129, mis(v(ml), v(l3l))),
    ("0.164 before", "0.8M exact Shapley, Mac against laptop", 0.164, mis(v(m8e), v(l8e))),
    ("0.212 before", "Mac 3M exact Shapley against Mac 0.8M exact Shapley", 0.212, mis(v(me), v(m8e))),
    ("0.068 before", "10M exact Shapley (1 seed) against Mac 3M exact Shapley (2 seeds)", 0.068, mis(v(xe), v(me))),
    ("0.071 before", "10M averaged leave-one-out (20 runs) against Mac 3M averaged leave-one-out (50 runs)", 0.071, mis(v(yl), v(ml))),
    ("0.294 printed", "10M equal split against 10M exact Shapley", 0.294, mis(eq, v(xe))),
    ("0.333 printed", "10M averaged leave-one-out, 20 runs, against 10M exact Shapley", 0.333, mis(v(yl), v(ye))),
    ("0.319 printed", "10M averaged leave-one-out, 50 runs, against 10M exact Shapley", 0.319, mis(v(xl), v(xe))),
    ("0.266 printed", "3M seed 0, averaged leave-one-out (50 runs) against its exact Shapley", 0.266, mis(v(sl), v(se))),
    ("0.274 printed", "3M seed 0, equal split against its exact Shapley", 0.274, mis(eq, v(se))),
    ("0.117 printed", "10M swap, 20 runs: leave-one-out own + Shapley other", 0.117, mis(swap_lo(ye, yl, yoe, yol), v(ye))),
    ("0.345 printed", "10M swap, 20 runs: Shapley own + leave-one-out other", 0.345, mis(swap_sh(ye, yl, yoe, yol), v(ye))),
    ("0.116 printed", "10M swap, 50 runs: leave-one-out own + Shapley other", 0.116, mis(swap_lo(xe, xl, xoe, xol), v(xe))),
    ("0.334 printed", "10M swap, 50 runs: Shapley own + leave-one-out other", 0.334, mis(swap_sh(xe, xl, xoe, xol), v(xe))),
]
bad = 0
for tag, k, want, got in checks:
    ok = abs(got - want) <= 0.0015
    bad += not ok
    print("  %-103s%.3f%s" % ("CHECK (%s): %s" % (tag, k), got, "" if ok else "   <-- NOT REPRODUCED"))
if bad:
    print("  %d known number(s) not reproduced: nothing new is printed" % bad)
    sys.exit(1)

rows = [
    ("10M averaged leave-one-out (50 runs) against Mac 3M averaged leave-one-out (50 runs)", mis(v(xl), v(ml))),
    ("10M averaged leave-one-out (50 runs) against Mac 0.8M averaged leave-one-out (50 runs)", mis(v(xl), v(m8l))),
    ("10M averaged leave-one-out: all 50 runs against the first 20", mis(v(xl), v(yl))),
    ("10M averaged leave-one-out: the 30 new runs alone against the first 20 (two separate sets of runs)", mis(v(nl), v(yl))),
    ("10M: the 30 new runs alone against 10M exact Shapley (derived; the first 20 alone: 0.333 printed)", mis(v(nl), v(xe))),
    ("across sizes: 10M averaged leave-one-out (50 runs) against Mac 3M exact Shapley (2 seeds)", mis(v(xl), v(me))),
    ("across sizes: Mac 3M averaged leave-one-out (50 runs) against 10M exact Shapley", mis(v(ml), v(xe))),
    ("across sizes: equal split against Mac 3M exact Shapley (2 seeds)", mis(eq, v(me))),
    ("pay nothing for other texts (Shapley own-text credit only) at 10M", mis(v(xoe), v(xe))),
    ("leave-one-out own-text credit only (no other-text credit) at 10M, 50 runs", mis(v(xol), v(xe))),
    ("leave-one-out own-text credit only (no other-text credit) at 10M, 20 runs", mis(v(yol), v(ye))),
    ("leave-one-out own-text credit only (no other-text credit) at 3M, 2 seeds", mis(v(mol), v(me))),
]
for k, x in rows:
    print("  %-103s%.3f" % (k, x))
q = lambda b, p: b[int(p * (len(b) - 1))]
print("  rounding band of the two derived rows (every printed cell redrawn within +-0.05, 2,000 times):")
print("    the 30 new runs against exact Shapley   %.3f to %.3f (all draws %.3f to %.3f)" % (q(band, 0.025), q(band, 0.975), band[0], band[-1]))
print("    the 30 new runs against the first 20    %.3f to %.3f (all draws %.3f to %.3f)" % (q(band20, 0.025), q(band20, 0.975), band20[0], band20[-1]))

labels = ("Mac 10M (1 seed, 50 runs)", "Mac 10M (1 seed, 20 runs)", "Mac 3M (seed 0 only)", "Mac 3M (2 seeds)", "Mac 0.8M (2 seeds)", "laptop 3M (1 seed)", "laptop 0.8M (2 seeds)")
print("  swap test, part of averaged leave-one-out's misallocation removed by Shapley's other-text credit:")
for lab, (n_, e_, l_, oe_, ol_) in zip(labels, T):
    base = mis(v(l_), v(e_))
    sw = mis(swap_lo(e_, l_, oe_, ol_), v(e_))
    print("    %-28s %.3f to %.3f  (%.0f%%)" % (lab, base, sw, 100 * (base - sw) / base))
sw30 = mis([o + (xe[a] - xoe[a]) for o, a in zip(own(t30, n50), names)], v(xe))
b30 = mis(v(nl), v(xe))
print("    %-28s %.3f to %.3f  (%.0f%%)" % ("Mac 10M, the 30 new runs", b30, sw30, 100 * (b30 - sw30) / b30))
print("  credit summed over the other authors' texts, all authors added up (0.001 nats per character):")
for lab, (n_, e_, l_, oe_, ol_) in zip(labels, T):
    so = 1000 * sum(e_[a] - oe_[a] for a in names); lo_ = 1000 * sum(l_[a] - ol_[a] for a in names)
    neg = sum(1 for a in names if l_[a] - ol_[a] < 0); negs = sum(1 for a in names if e_[a] - oe_[a] < 0)
    nosh = 1000 * sum(l_[a] - ol_[a] for a in names if a != "shakespeare")
    print("    %-26s exact Shapley %+8.1f (negative for %d of %d authors)   averaged leave-one-out %+8.1f (negative for %d of %d; %+.1f without Shakespeare)" % (lab, so, negs, len(names), lo_, neg, len(names), nosh))
print("  averaged leave-one-out minus the equal split, by the number of runs averaged (the summaries' printed rows):")
print("    %-28s %7s  " % ("", "equal") + "  ".join("%14s" % ("%d run%s" % (n, "" if n == 1 else "s")) for n in (1, 2, 5, 10, 20, 50)))
for lab, r in zip(labels, R):
    by = r["loo_fresh_runs"]["by_runs_averaged"]
    cells = ["%14s" % ("%.3f (%+.3f)" % (by[n]["mean"], by[n]["mean"] - r["equal_split"]) if n in by else "") for n in (1, 2, 5, 10, 20, 50)]
    print("    %-28s %7.3f  " % (lab, r["equal_split"]) + "  ".join(cells))
print("  averaged leave-one-out shares   author: Mac 10M 50 runs, the first 20, the 30 new alone (derived), Mac 3M (50 runs), Mac 0.8M (50 runs); then exact Shapley at 10M")
cols = [C.shares(v(d)) for d in (xl, yl, nl, ml, m8l, xe)]
for i, a in enumerate(names):
    print("    %-12s " % a + "  ".join("%.3f" % c[i] for c in cols[:5]) + "    " + "%.3f" % cols[5][i])
