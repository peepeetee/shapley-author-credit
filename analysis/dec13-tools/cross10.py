"""Distances between the Mac's 10M summary (one seed) and the 3M and 0.8M summaries, from the credit tables that
summary.py prints for held-out text (row sums, matched by author name). Uses compare.py's own load, shares and
misallocated. Usage: python cross10.py MAC_10M MAC_3M_SEED0 MAC_3M_2SEEDS MAC_08M LAPTOP_3M LAPTOP_08M"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "rerun"))
import compare as C

def tot(path):
    data, _ = C.load(path)
    r = [x for x in data["results"] if x["utility"] == "held-out text"][0]
    names = data["authors"]
    ex, lo = r["shapley_credit_by_text_author"], r["loo_fresh_runs"]["credit_by_text_author"]
    exact = {a: sum(row) for a, row in zip(names, ex)}
    loo = {a: sum(row) for a, row in zip(names, lo)}
    own_e = {a: ex[i][i] for i, a in enumerate(names)}
    own_l = {a: lo[i][i] for i, a in enumerate(names)}
    return names, exact, loo, own_e, own_l

T = [tot(p) for p in sys.argv[1:7]]
(xn, xe, xl, xoe, xol), (sn, se, sl, soe, sol), (mn, me, ml, moe, mol), (m8n, m8e, m8l, m8oe, m8ol), (l3n, l3e, l3l, l3oe, l3ol), (l8n, l8e, l8l, l8oe, l8ol) = T
assert all(sorted(t[0]) == sorted(xn) for t in T), "author sets differ"
names = sorted(xn)
v = lambda d: [d[a] for a in names]
mis = C.misallocated
eq = [1.0] * len(names)
def swap(own_from, own_tot_from, other_tot, other_own):
    # credit = own-text credit from one method + other-text credit from the other
    return [own_from[a] + (other_tot[a] - other_own[a]) for a in names]
rows = [
    ("CHECK (0.102 before): Mac 3M exact Shapley (2 seeds) against laptop 3M", mis(v(me), v(l3e))),
    ("CHECK (0.129 before): averaged leave-one-out at 3M on the two machines", mis(v(ml), v(l3l))),
    ("CHECK (0.164 before): 0.8M exact Shapley, Mac against laptop", mis(v(m8e), v(l8e))),
    ("CHECK (0.212 before): Mac 3M exact Shapley against Mac 0.8M exact Shapley", mis(v(me), v(m8e))),
    ("CHECK (0.333 printed): 10M averaged leave-one-out against 10M exact Shapley", mis(v(xl), v(xe))),
    ("CHECK (0.294 printed): 10M equal split against 10M exact Shapley", mis(eq, v(xe))),
    ("CHECK (0.266 printed): 3M seed 0, averaged leave-one-out (50 runs) against its exact Shapley", mis(v(sl), v(se))),
    ("CHECK (0.274 printed): 3M seed 0, equal split against its exact Shapley", mis(eq, v(se))),
    ("CHECK (0.117 printed): 10M swap, leave-one-out own + Shapley other", mis(swap(xol, xl, xe, xoe), v(xe))),
    ("CHECK (0.345 printed): 10M swap, Shapley own + leave-one-out other", mis(swap(xoe, xe, xl, xol), v(xe))),
    ("10M exact Shapley (1 seed) against Mac 3M exact Shapley (2 seeds)", mis(v(xe), v(me))),
    ("10M exact Shapley (1 seed) against Mac 3M exact Shapley (seed 0 only)", mis(v(xe), v(se))),
    ("10M exact Shapley against the laptop's 3M exact Shapley (1 seed)", mis(v(xe), v(l3e))),
    ("10M exact Shapley against Mac 0.8M exact Shapley (2 seeds)", mis(v(xe), v(m8e))),
    ("10M exact Shapley against the laptop's 0.8M exact Shapley (2 seeds)", mis(v(xe), v(l8e))),
    ("10M averaged leave-one-out (20 runs) against Mac 3M averaged leave-one-out (50 runs)", mis(v(xl), v(ml))),
    ("10M averaged leave-one-out (20 runs) against Mac 0.8M averaged leave-one-out (50 runs)", mis(v(xl), v(m8l))),
    ("across sizes: 10M averaged leave-one-out against Mac 3M exact Shapley (2 seeds)", mis(v(xl), v(me))),
    ("across sizes: Mac 3M averaged leave-one-out against 10M exact Shapley", mis(v(ml), v(xe))),
    ("across sizes: equal split against Mac 3M exact Shapley (2 seeds)", mis(eq, v(me))),
    ("across sizes: pay nothing for other texts (Shapley own-text credit only) at 10M", mis(v(xoe), v(xe))),
    ("across sizes: pay nothing for other texts (Shapley own-text credit only) at 3M, 2 seeds", mis(v(moe), v(me))),
    ("leave-one-out own-text credit only (no other-text credit) at 10M", mis(v(xol), v(xe))),
    ("leave-one-out own-text credit only (no other-text credit) at 3M, 2 seeds", mis(v(mol), v(me))),
]
for k, x in rows:
    print(f"  {k:<92}{x:.3f}")
def frac(a, b):
    return (a - b) / a
print("  swap test, part of averaged leave-one-out's misallocation removed by Shapley's other-text credit:")
for lab, (n_, e_, l_, oe_, ol_) in (("Mac 10M (1 seed, 20 runs)", T[0]), ("Mac 3M (seed 0 only)", T[1]), ("Mac 3M (2 seeds)", T[2]), ("Mac 0.8M (2 seeds)", T[3]), ("laptop 3M (1 seed)", T[4]), ("laptop 0.8M (2 seeds)", T[5])):
    vv = lambda d: [d[a] for a in names]
    base = mis(vv(l_), vv(e_))
    sw = mis([ol_[a] + (e_[a] - oe_[a]) for a in names], vv(e_))
    print("    %-28s %.3f to %.3f  (%.0f%%)" % (lab, base, sw, 100 * frac(base, sw)))
print("  credit summed over the other authors' texts, all authors added up (0.001 nats per character):")
for lab, (n_, e_, l_, oe_, ol_) in (("Mac 10M", T[0]), ("Mac 3M (2 seeds)", T[2]), ("Mac 0.8M", T[3]), ("laptop 3M", T[4]), ("laptop 0.8M", T[5])):
    so = 1000 * sum(e_[a] - oe_[a] for a in names); lo_ = 1000 * sum(l_[a] - ol_[a] for a in names)
    neg = sum(1 for a in names if l_[a] - ol_[a] < 0); negs = sum(1 for a in names if e_[a] - oe_[a] < 0)
    nosh = 1000 * sum(l_[a] - ol_[a] for a in names if a != "shakespeare")
    print("    %-18s exact Shapley %+8.1f (negative for %d of %d authors)   averaged leave-one-out %+8.1f (negative for %d of %d; %+.1f without Shakespeare)" % (lab, so, negs, len(names), lo_, neg, len(names), nosh))
print("  exact Shapley shares   author: Mac 10M, Mac 3M seed 0, Mac 3M 2 seeds, laptop 3M, Mac 0.8M, laptop 0.8M")
cols = [C.shares(v(d)) for d in (xe, se, me, l3e, m8e, l8e)]
for i, a in enumerate(names):
    print("    %-12s " % a + "  ".join("%.3f" % c[i] for c in cols))
print("  averaged leave-one-out shares   author: Mac 10M (20 runs), Mac 3M (50 runs), Mac 0.8M (50 runs)")
cols = [C.shares(v(d)) for d in (xl, ml, m8l)]
for i, a in enumerate(names):
    print("    %-12s " % a + "  ".join("%.3f" % c[i] for c in cols))
