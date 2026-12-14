"""The Mac's 3M table with three seeds (Dec 13, 2026) beside the two-seed and seed-0 tables: what the third seed
changed. Everything is computed from what summary.py and grad_rerun.py print (credit tables with one decimal in
0.001 nats per character, shares with three decimals, per-model rows), with compare.py's own load, shares and
misallocated. It changes no files.

    python cross3s.py SEED0 TWO_SEEDS THREE_SEEDS LAPTOP_3M MAC_10M GRAD_2SEEDS GRAD_3SEEDS [COMPARE_DIR]

Exact Shapley is linear in the utility, and the truth is exact Shapley on the utility averaged over the seeds, so
the seeds' own tables follow from the printed ones: seed 1 = 2 * (two seeds) - seed 0, seed 2 = 3 * (three
seeds) - 2 * (two seeds), cell by cell. Rounding grows with it (a cell of seed 2 is good to about +-0.25), so
the script first reproduces known numbers and stops with exit code 1 if one is off by more than 0.004 (derived
seeds) or 0.0015 (the rest); the band at the end redraws every printed cell within its rounding 2,000 times."""
import math, os, random, re, sys

sys.path.insert(0, sys.argv[8] if len(sys.argv) > 8 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "rerun"))
import compare as C

def held(path):
    data, _ = C.load(path)
    return data["authors"], [x for x in data["results"] if x["utility"] == "held-out text"][0]

p0, p2, p3, pl, px, g2, g3 = sys.argv[1:8]
(n0, r0), (n2, r2), (n3, r3), (nl, rl), (nx, rx) = [held(p) for p in (p0, p2, p3, pl, px)]
assert n0 == n2 == n3, "the three Mac tables list the authors in different orders"
assert (r0["seeds"], r2["seeds"], r3["seeds"]) == (1, 2, 3), "wrong files: seeds %s" % ((r0["seeds"], r2["seeds"], r3["seeds"]),)
names = n3
E = lambda r: r["shapley_credit_by_text_author"]
L = lambda r: r["loo_fresh_runs"]["credit_by_text_author"]
assert L(r2) == L(r3) == L(r0), "the fresh leave-one-out tables differ between the Mac files"
mis, eq = C.misallocated, [1.0] * len(names)
rows_ = lambda tb: [sum(row) for row in tb]
own = lambda tb: [tb[i][i] for i in range(len(tb))]
comb = lambda parts: [[sum(w * t[i][j] for w, t in parts) for j in range(len(names))] for i in range(len(names))]
def seeds_of(t0, t2, t3):
    s0 = t0; s1 = comb([(2, t2), (-1, t0)]); s2 = comb([(3, t3), (-2, t2)])
    return s0, s1, s2
S0, S1, S2 = seeds_of(E(r0), E(r2), E(r3))
T2, T3, LO = E(r2), E(r3), L(r3)
mean = lambda a, b: comb([(0.5, a), (0.5, b)])
def other(order, d):                     # a table in another file, rows put in this file's author order
    idx = [order.index(a) for a in names]
    return [sum(d[i]) for i in idx]
lap, ten = other(nl, E(rl)), other(nx, E(rx))
lap_loo = other(nl, L(rl))
vol = r3["volume_shares"]
swap_lo = [o + (e - eo) for o, e, eo in zip(own(LO), rows_(T3), own(T3))]
swap_sh = [eo + (l - o) for eo, l, o in zip(own(T3), rows_(LO), own(LO))]

def grad(path):
    text = open(path, encoding="utf-8").read()
    out = {"main": {}, "more": {}, "shares": {}}
    for m in re.finditer(r"^  (text similarity|LoGra|TRAK, 1 model|influence functions|TRAK, 8 models) +(\d\.\d+)   \(leave", text, re.M):
        out["main"][m.group(1)] = float(m.group(2))
    for m in re.finditer(r"^  (LoGra|TRAK, 1 model|influence functions) +(\d\.\d+) \+/- (\d\.\d+)   \((\d+) models: ([^)]*)\)", text, re.M):
        out["more"][m.group(1)] = (float(m.group(2)), float(m.group(3)), [float(v) for v in m.group(5).split(", ")])
        assert len(out["more"][m.group(1)][2]) == int(m.group(4))
    part = text.split("\nshares\n")[1].split("\ncredit;")[0]
    for line in part.splitlines():
        label = line[2:25].strip()
        pairs = re.findall(r"(\S+) (\d\.\d+)", line[25:])
        d = dict((a, float(v)) for a, v in pairs)
        out["shares"][label] = [d[a] for a in names]
    out["equal"] = float(re.search(r"^  equal split +(\d\.\d+)", text, re.M).group(1))
    return out
G2, G3 = grad(g2), grad(g3)
T95 = {3: 3.1824, 4: 2.7764, 7: 2.3646, 8: 2.3060}           # two-sided 95% t quantiles by degrees of freedom
def tint(v):
    m = sum(v) / len(v); sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return m, T95[len(v) - 1] * sd / math.sqrt(len(v))

t3s = C.shares(rows_(T3))
checks = [
    ("0.032 printed, two seeds", "seed 0 against seed 1 (seed 1 derived)", 0.032, mis(rows_(S0), rows_(S1)), 0.004),
    ("0.030 printed", "seed 0 against seeds 1 and 2 averaged (derived)", 0.030, mis(rows_(S0), rows_(mean(S1, S2))), 0.004),
    ("0.025 printed", "seed 1 against seeds 0 and 2 averaged (derived)", 0.025, mis(rows_(S1), rows_(mean(S0, S2))), 0.004),
    ("0.032 printed", "seed 2 against seeds 0 and 1 averaged (derived)", 0.032, mis(rows_(S2), rows_(T2)), 0.004),
    ("0.270 printed", "equal split against the three-seed truth", 0.270, mis(eq, rows_(T3)), 0.0015),
    ("0.265 printed", "averaged leave-one-out (50 runs) against the three-seed truth", 0.265, mis(rows_(LO), rows_(T3)), 0.0015),
    ("0.298 printed", "pay-by-volume against the three-seed truth", 0.298, mis(vol, rows_(T3)), 0.0015),
    ("0.203 printed", "swap, three seeds: leave-one-out own + Shapley other", 0.203, mis(swap_lo, rows_(T3)), 0.0015),
    ("0.301 printed", "swap, three seeds: Shapley own + leave-one-out other", 0.301, mis(swap_sh, rows_(T3)), 0.0015),
    ("0.102 before", "two-seed truth against the laptop's 3M", 0.102, mis(rows_(T2), lap), 0.0015),
    ("0.068 before", "two-seed truth against the Mac's 10M", 0.068, mis(rows_(T2), ten), 0.0015),
]
for k in ("text similarity", "LoGra", "TRAK, 1 model", "influence functions", "TRAK, 8 models"):
    checks.append(("%.3f printed" % G3["main"][k], "%s shares against the three-seed truth's printed shares" % k, G3["main"][k], mis(G3["shares"][k], G3["shares"]["exact Shapley"]), 0.003))
for k in ("LoGra", "TRAK, 1 model", "influence functions"):
    m, h, v = G3["more"][k]; mm, hh = tint(v)
    checks.append(("%.3f +/- %.3f printed" % (m, h), "%s, mean of the %d more models" % (k, len(v)), m, mm, 0.0015))
    checks.append(("%.3f +/- %.3f printed" % (m, h), "%s, 95%% t half-width over the %d more models" % (k, len(v)), h, hh, 0.0015))
known2 = {"TRAK, 1 model": (0.244, 0.015), "LoGra": (0.264, 0.022), "influence functions": (0.272, 0.025)}
for k, (m, h) in known2.items():
    mm, hh = tint([G2["main"][k]] + G2["more"][k][2])
    checks.append(("%.3f +/- %.3f before" % (m, h), "%s over all models, two seeds: mean" % k, m, mm, 0.0015))
    checks.append(("%.3f +/- %.3f before" % (m, h), "%s over all models, two seeds: half-width" % k, h, hh, 0.0015))
bad = 0
for tag, k, want, got, tol in checks:
    ok = abs(got - want) <= tol
    bad += not ok
    print("  %-104s%.3f%s" % ("CHECK (%s): %s" % (tag, k), got, "" if ok else "   <-- NOT REPRODUCED"))
if bad:
    print("  %d known number(s) not reproduced: nothing new is printed" % bad); sys.exit(1)

rows = [
    ("seed 0 against seed 2 (derived)", mis(rows_(S0), rows_(S2))),
    ("seed 1 against seed 2 (derived)", mis(rows_(S1), rows_(S2))),
    ("two-seed truth against three-seed truth (what the third seed moved)", mis(rows_(T2), rows_(T3))),
    ("seed 0 alone against the three-seed truth", mis(rows_(S0), rows_(T3))),
    ("seed 1 alone against the three-seed truth (derived)", mis(rows_(S1), rows_(T3))),
    ("seed 2 alone against the three-seed truth (derived)", mis(rows_(S2), rows_(T3))),
    ("three-seed truth against the laptop's 3M (two base models of one size)", mis(rows_(T3), lap)),
    ("three-seed truth against the Mac's 10M (one seed)", mis(rows_(T3), ten)),
    ("averaged leave-one-out on the two machines (unchanged by the third seed)", mis(rows_(LO), lap_loo)),
    ("pay nothing for other texts (Shapley own-text credit only), three seeds", mis(own(T3), rows_(T3))),
    ("leave-one-out own-text credit only, three seeds", mis(own(LO), rows_(T3))),
]
for k, x in rows:
    print("  %-104s%.3f" % (k, x))
print("  averaged leave-one-out (50 runs) and the equal split, graded against each truth:")
for lab, t in (("seed 0 alone", S0), ("seed 1 alone (derived)", S1), ("seed 2 alone (derived)", S2), ("two seeds", T2), ("three seeds", T3)):
    a, b = mis(rows_(LO), rows_(t)), mis(eq, rows_(t))
    sw = mis([o + (e - eo) for o, e, eo in zip(own(LO), rows_(t), own(t))], rows_(t))
    print("    %-24s leave-one-out %.3f   equal split %.3f   difference %+.3f   pay-by-volume %.3f   swap test %.3f to %.3f (%.0f%%)" % (lab, a, b, a - b, mis(vol, rows_(t)), a, sw, 100 * (a - sw) / a))
rng = random.Random(3)
jit = lambda tb, h=0.00005: [[c + rng.uniform(-h, h) for c in row] for row in tb]
def draw():
    a, b, c = seeds_of(jit(E(r0)), jit(E(r2)), jit(E(r3)))
    return mis(rows_(a), rows_(b)), mis(rows_(a), rows_(c)), mis(rows_(b), rows_(c))
band = [draw() for _ in range(2000)]
print("  rounding band of the derived seed-to-seed distances (every printed cell redrawn within +-0.05, 2,000 times; 95%):")
for i, lab in enumerate(("seed 0 against seed 1", "seed 0 against seed 2", "seed 1 against seed 2")):
    v = sorted(b[i] for b in band)
    print("    %-24s %.3f to %.3f" % (lab, v[int(0.025 * 1999)], v[int(0.975 * 1999)]))
print("  methods without retraining, every all-author model (the main one and the more models): mean, 95% t half-width, models below the equal split")
for lab, G in (("two seeds", G2), ("three seeds", G3)):
    for k in ("TRAK, 1 model", "LoGra", "influence functions"):
        v = [G["main"][k]] + G["more"][k][2]; m, h = tint(v)
        print("    %-12s %-20s %.3f +/- %.3f   (%d models; main model %.3f; %d of %d below the equal split's %.3f, %d equal to it at three decimals)" % (lab, k, m, h, len(v), G["main"][k], sum(x < G["equal"] for x in v), len(v), G["equal"], sum(x == G["equal"] for x in v)))
    print("    %-12s %-20s %.3f, text similarity %.3f, equal split %.3f" % (lab, "TRAK, 8 models", G["main"]["TRAK, 8 models"], G["main"]["text similarity"], G["equal"]))
print("  exact Shapley shares   author: seed 0, seed 1 (derived), seed 2 (derived), two seeds, three seeds, laptop 3M, Mac 10M")
cols = [C.shares(x) for x in (rows_(S0), rows_(S1), rows_(S2), rows_(T2), rows_(T3), lap, ten)]
for i, a in enumerate(names):
    print("    %-12s " % a + "  ".join("%.3f" % c[i] for c in cols))
