"""How an author's gain changes with coalition size, and where leave-one-out (LOO) leaves Shapley. Nov 27, 2026.

    python floor_analysis_nov27.py truth_nov26.json run12x:run12x rundup:dup run8b:run8 run8c:run8

Each argument is FOLDER:GROUPSET. Reads FOLDER/utility.pt (its held_out table: runs x 2**n coalitions x texts, the
coalition index is a bit mask over players) and FOLDER/loo_runs.pt (fresh runs x (1 + players) x texts). Needs only
PyTorch and changes no files. Credit is in units of 0.001 log-likelihood per character. Written without angle
brackets or ampersands on purpose, so it survives being pasted.
"""
import json
import math
import sys

import torch

torch.set_default_dtype(torch.float64)
GROUPS = {
    "run12x": {"Austen": ["austen_a", "austen_b"], "Victorian": ["dickens", "trollope", "eliot"],
               "Brontes": ["anne", "charlotte", "emily"], "distinct": ["shakespeare", "whitman", "twain", "doyle"]},
    "run8": {"Austen": ["austen_a", "austen_b"], "Victorian": ["dickens", "trollope"],
             "distinct": ["shakespeare", "whitman", "twain", "doyle"]},
    "dup": {"Doyle pair": ["doyle", "doyle_copy"], "Victorian": ["dickens", "trollope"],
            "other distinct": ["shakespeare", "whitman", "twain"]},
}
T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201}


def shares(c):  # (..., players): negative credit is paid 0; an equal split if nobody has positive credit
    paid = c.clamp(min=0)
    s = paid.sum(-1, keepdim=True)
    return torch.where(s.gt(0), paid / s.clamp(min=1e-300), torch.full_like(paid, 1 / paid.shape[-1]))


def mis(a, b):
    return 0.5 * (shares(a) - shares(b)).abs().sum(-1)


def bits(n):
    masks = torch.arange(2 ** n)
    return masks, [torch.div(masks, 2 ** i, rounding_mode="floor") % 2 for i in range(n)]


def strata(table, n):
    """table (..., 2**n, texts) to (..., players, sizes, texts): player i's mean gain from joining s others."""
    masks, bit = bits(n)
    sizes = sum(bit)
    out = []
    for i in range(n):
        without = masks[bit[i] == 0]
        gain = table.index_select(-2, without + 2 ** i) - table.index_select(-2, without)
        sz = sizes[without]
        out.append(torch.stack([gain.index_select(-2, torch.nonzero(sz == s).flatten()).mean(-2) for s in range(n)], -2))
    return torch.stack(out, -3)


def interactions(table, n):
    """Pair interaction (n, n, texts): how much j's presence changes i's gain, averaged like Shapley over the rest."""
    masks, bit = bits(n)
    sizes = sum(bit)
    out = torch.zeros(n, n, table.shape[-1])
    for i in range(n):
        for j in range(i + 1, n):
            rest = masks[(bit[i] + bit[j]) == 0]
            d = table[rest + 2 ** i + 2 ** j] - table[rest + 2 ** i] - table[rest + 2 ** j] + table[rest]
            w = torch.tensor([1 / ((n - 1) * math.comb(n - 2, int(s))) for s in sizes[rest]])
            out[i, j] = out[j, i] = (w[:, None] * d).sum(0)
    return out


def ci(x):  # 95% half-width over the first dimension
    r = x.shape[0]
    return T95.get(r - 1, 1.96) * x.std(0) / r ** 0.5


def row(label, values, fmt="%8.1f", width=12):
    return label.ljust(width) + "".join(fmt % float(v) for v in values)


def analyse(folder, group_set, info):
    saved = torch.load(folder + "/utility.pt", map_location="cpu")
    names, held = list(saved["authors"]), saved["held_out"].double()
    runs, n, texts = held.shape[0], len(names), held.shape[2]
    loo = torch.load(folder + "/loo_runs.pt", map_location="cpu").double()
    loo = loo[:, :1] - loo[:, 1:]  # (fresh runs, players, texts)
    fresh = loo.shape[0]
    print("\n######## %s: %d players, %d texts, %d full runs, %d fresh LOO runs" % (folder, n, texts, runs, fresh))

    D = strata(held.mean(0), n)   # (players, sizes, texts), from the run-averaged table
    Dr = strata(held, n)          # (runs, players, sizes, texts)
    phi, T, Tr = D.mean(1), D.sum(-1), Dr.sum(-1)
    phi_tot = T.mean(1)
    truth = torch.tensor(info["truth_credit_author_by_text"])
    print("check: Shapley from the size strata equals truth_nov26.json to within %.2e" % float((phi - truth).abs().max()))
    Lm, Lr = loo.mean(0), loo.sum(-1)
    Lt, Lse = Lr.mean(0), Lr.std(0) / fresh ** 0.5
    equal = float(mis(torch.ones(n), phi_tot))
    print("equal split %.4f; fresh LOO (all %d runs averaged) %.4f; last-in gain from the %d full runs %.4f"
          % (equal, fresh, float(mis(Lt, phi_tot)), runs, float(mis(T[:, n - 1], phi_tot))))

    print("\nA. Pay each player by their mean gain when joining a coalition of s others (s = %d is LOO)." % (n - 1))
    print("   Misallocated against Shapley: from the run-averaged table, per run (mean, 95% half-width), and the")
    print("   distance between the same shares from two halves of the runs (a noise gauge).")
    print("   s   averaged  per-run   +-      halves")
    half_a, half_b = Tr[0::2].mean(0), Tr[1::2].mean(0)
    for s in range(n):
        per = mis(Tr[:, :, s], phi_tot)
        print("  %2d   %7.4f  %7.4f  %6.4f  %7.4f" % (s, float(mis(T[:, s], phi_tot)), float(per.mean()), float(ci(per)),
                                                      float(mis(half_a[:, s], half_b[:, s]))))
    cum = torch.stack([T[:, :s + 1].mean(1) for s in range(n)], 1)   # mean gain over sizes 0..s
    top = torch.stack([T[:, s:].mean(1) for s in range(n)], 1)       # mean gain over sizes s..n-1
    print(row("  sizes 0..s", [mis(cum[:, s], phi_tot) for s in range(n)], "%7.3f", 14))
    print(row("  sizes s..last", [mis(top[:, s], phi_tot) for s in range(n)], "%7.3f", 14))

    pick = sorted(set([0, 1, 2, n // 2, n - 2, n - 1]))
    k = 1000.0
    print("\nB. Total credit per player, by coalition size joined (x1000). LOO200 = fresh runs averaged, se = its")
    print("   standard error. raw = LOO200 / Shapley in credit units; the last two columns are revenue shares.")
    print("player".ljust(12) + " Shapley" + "".join("    s=%-2d" % s for s in pick) + "  LOO200      se     raw  Sh.share LOO.share")
    sh_s, sh_l = shares(phi_tot), shares(Lt)
    for i, name in enumerate(names):
        raw = "%8.2f" % float(Lt[i] / phi_tot[i]) if round(abs(float(phi_tot[i])) * k, 1) != 0 else "       -"
        print(row(name, [phi_tot[i] * k] + [T[i, s] * k for s in pick] + [Lt[i] * k, Lse[i] * k]) + raw
              + "%10.3f%10.3f" % (float(sh_s[i]), float(sh_l[i])))
    print(row("all players", [phi_tot.sum() * k] + [T[:, s].sum() * k for s in pick] + [Lt.sum() * k, Lr.sum(1).std() / fresh ** 0.5 * k])
          + "%8.2f" % float(Lt.sum() / phi_tot.sum()))

    if texts == n:
        own = torch.stack([D[i, :, i] for i in range(n)])  # (players, sizes): gain on the player's own text
        other = T - own
        lo_own = torch.stack([loo[:, i, i] for i in range(n)], 1)  # (fresh, players)
        lo_other = Lr - lo_own
        print("\nC. The same split into the player's own text and all other texts (x1000).")
        print("player".ljust(12) + "  own: Shapley" + "".join("    s=%-2d" % s for s in pick) + "  LOO200      se"
              + "   | other: Shapley" + "    s=0 " + "    s=%-2d" % (n - 1) + "  LOO200      se")
        for i, name in enumerate(names):
            a = [own[i].mean() * k] + [own[i, s] * k for s in pick] + [lo_own[:, i].mean() * k, lo_own[:, i].std() / fresh ** 0.5 * k]
            b = [other[i].mean() * k, other[i, 0] * k, other[i, n - 1] * k, lo_other[:, i].mean() * k, lo_other[:, i].std() / fresh ** 0.5 * k]
            print(row(name, a[:1], "%14.1f") + "".join("%8.1f" % float(v) for v in a[1:]) + "   |" + "%15.1f" % float(b[0])
                  + "".join("%8.1f" % float(v) for v in b[1:]))
        print("   own-text gain when joining last, as a fraction of the gain when alone (s = %d over s = 0), per run:" % (n - 1))
        keep = Dr[:, range(n), :, range(n)]  # (players, runs, sizes)
        frac = keep[:, :, n - 1] / keep[:, :, 0]
        print("   " + ", ".join("%s %.2f+-%.2f" % (names[i], float(frac[i].mean()), float(ci(frac[i]))) for i in range(n)))
        mid = keep[:, :, n // 2] / keep[:, :, 0]
        print("   and when joining %d others: " % (n // 2) + ", ".join("%s %.2f" % (names[i], float(mid[i].mean())) for i in range(n)))

    print("\nD. Groups: summed total credit by coalition size (x1000), with a 95%% half-width over the %d full runs." % runs)
    print("group".ljust(16) + " Shapley" + "".join("    s=%-2d" % s for s in range(n)) + "  LOO200      se     raw")
    for gname, members in GROUPS[group_set].items():
        ix = [names.index(m) for m in members if m in names]
        g, gr = T[ix].sum(0), Tr[:, ix].sum(1)
        gl = Lr[:, ix].sum(1)
        print(row(gname, [phi_tot[ix].sum() * k] + [v * k for v in g] + [gl.mean() * k, gl.std() / fresh ** 0.5 * k], width=16)
              + "%8.2f" % float(gl.mean() / phi_tot[ix].sum()))
        print(row("  +-", [ci(gr.mean(1)) * k] + [v * k for v in ci(gr)], width=16))
        if texts == n:
            go = torch.stack([Dr[:, i, :, i] for i in ix]).sum(0)  # (runs, sizes) own-text part
            print(row("  own texts", [go.mean() * k] + [v * k for v in go.mean(0)], width=16))
            print(row("  other texts", [(gr - go).mean() * k] + [v * k for v in (gr - go).mean(0)], width=16))

    inter = interactions(held.mean(0), n)
    tot = inter.sum(-1)
    short = [m[:6] for m in names]
    print("\nE. Pair interactions on total credit (x1000): how much the column player's presence changes the row player's")
    print("   gain, averaged over coalitions of the others as Shapley does. Negative means they replace each other.")
    print(" " * 12 + "".join("%8s" % m for m in short) + "     sum")
    for i, name in enumerate(names):
        print(row(name, list(tot[i] * k) + [tot[i].sum() * k]))
    print(row("LOO-Shapley", [(T[i, n - 1] - phi_tot[i]) * k for i in range(n)]) + "   (last-in gain minus Shapley, full runs)")
    print(row("half the sum", [tot[i].sum() * k / 2 for i in range(n)]) + "   (what pair interactions alone predict)")
    if texts == n:
        print("   the same on the row player's OWN text only:")
        print(" " * 12 + "".join("%8s" % m for m in short) + "     sum")
        for i, name in enumerate(names):
            r = inter[i, :, i] * k
            print(row(name, list(r) + [r.sum()]))


def main():
    info = json.load(open(sys.argv[1]))
    for arg in sys.argv[2:]:
        folder, group_set = arg.split(":")
        try:
            analyse(folder, group_set, info[folder])
        except Exception as e:  # keep going so one bad folder does not hide the others
            print("\n######## %s: FAILED: %r" % (folder, e))


if __name__ == "__main__":
    main()
