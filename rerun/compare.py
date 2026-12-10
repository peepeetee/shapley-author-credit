"""Side by side: the report's numbers (0.8M model, 64 context, 12 authors) and one or more rerun summaries.

    python compare.py LABEL=PATH [LABEL=PATH ...] [--section "held-out text"]
    python compare.py --check summary.json summary.txt

PATH is a summary.json written by summary.py, or the text summary.py printed (the parser below reads the same
numbers at the printed precision, for a machine whose files cannot be copied). --check reads both forms of one
summary and stops with exit code 1 if a number in the text is not the JSON's number, so a copy that went wrong on
the way is caught. Pure Python, changes no files. Dec 9, 2026.

Everything below the misallocation rows is computed here from the two credit tables that summary.py prints
(exact Shapley and averaged leave-one-out, by the author of the text):
  group ratio    the group's leave-one-out revenue share divided by its exact Shapley share
  own / other    an author's credit on their own text, and summed over the other authors' texts
  swap test      leave-one-out's own-text credit with Shapley's other-text credit, and the other way round,
                 each graded against exact Shapley like any other method
These use one text per author, so they are printed for the held-out text only.
"""
import json
import re
import sys

GROUPS = {"Austen": ["austen", "austen_a", "austen_b"], "Victorians": ["dickens", "trollope", "eliot"],
          "Brontes": ["anne", "charlotte", "emily"], "distinct styles": ["shakespeare", "whitman", "twain", "doyle"]}

# The report as it stands (report/report.tex of Nov 27, 2026). Sources: report/loo_analysis_nov26.txt (equal split,
# averaged leave-one-out, group ratios), report/floor_analysis_nov27.txt and report/error-check-nov26.md items 30-31
# (own / other, swap test), report.tex itself for the rest. 12 authors, 11 full runs, 200 fresh leave-one-out runs.
REPORT = {
    "models per leave-one-out run": "13",
    "equal split": "0.295",
    "pay-by-volume": "0.35",
    "exact Shapley, one run against the others": "0.035",
    "leave-one-out, one full run": "0.44 +-0.12",
    "one full run and Monte Carlo are graded against": "all 11 runs",
    "leave-one-out, 1 fresh run": "0.442",
    "leave-one-out, 10 fresh runs": "0.308",
    "leave-one-out, 20 fresh runs": "0.282",
    "leave-one-out, 50 fresh runs": "0.257",
    "leave-one-out, all fresh runs": "0.246 (200 runs; 0.210 to 0.301)",
    "Monte Carlo Shapley, 1 x leave-one-out's models": "0.49",
    "Monte Carlo Shapley, 12 x": "0.25",
    "Monte Carlo Shapley, 20 x": "0.20",
    "Monte Carlo Shapley, 40 x": "0.14",
    "names the text's author: exact Shapley": "1.00",
    "names the text's author: one leave-one-out run": "0.69",
    "names the text's author: averaged leave-one-out": "0.92",
    "Shapley share of Shakespeare": "0.000",
    "Shapley share of Whitman": "0.000",
    "group ratio, Austen": "1.48 (two halves)",
    "group ratio, Victorians": "1.03",
    "group ratio, Brontes": "0.56",
    "group ratio, distinct styles": "2.10",
    "Brontes: part of Shapley credit earned on other texts": "0.47",
    "leave-one-out's own-text credit / Shapley's": "0.49",
    "swap: leave-one-out own + Shapley other": "0.131",
    "swap: Shapley own + leave-one-out other": "0.229",
}


def shares(credit):
    paid = [max(c, 0.0) for c in credit]
    total = sum(paid)
    return [p / total for p in paid] if total > 0 else [1 / len(paid)] * len(paid)


def misallocated(credit, reference):
    return 0.5 * sum(abs(a - b) for a, b in zip(shares(credit), shares(reference)))


def numbers(text):
    return [float(v) for v in re.findall(r"[-+]?\d+\.\d+", text)]


def parse_text(text):
    """The printed summary -> the same structure as summary.json, with the printed precision."""
    names, results, r, table = None, [], None, None
    for line in text.splitlines():
        m = re.match(r"=== (.*): (\d+) texts, (\d+) finished seed", line)
        if m:
            r = {"utility": m.group(1), "texts": int(m.group(2)), "seeds": int(m.group(3)),
                 "monte_carlo": {"budget": [], "models_used": [], "misallocated": []}, "exact_shapley_one_seed": None}
            results.append(r)
            table = None
            continue
        if r is None:
            continue
        if line.strip().startswith("graded against exact Shapley on:"):
            r["truth_from_separate_runs"] = "THE SAME SEED" not in line
            continue
        m = re.match(r"(exact Shapley|leave-one-out|pay-by-volume) shares:\s+(.*)", line)
        if m:
            body = re.sub(r"\(\d+ fresh runs averaged\)", "", m.group(2))
            pairs = re.findall(r"(\S+) (\d+\.\d+)", body)
            names = names or [a for a, _ in pairs]
            values = [float(v) for _, v in pairs]
            if m.group(1) == "exact Shapley":
                r["shapley_shares"] = values
            elif m.group(1) == "pay-by-volume":
                r["volume_shares"] = values
            else:
                r.setdefault("loo_fresh_runs", {"by_runs_averaged": {}})["shares_all_runs"] = values
            continue
        if line.startswith("top-credited author"):
            m = re.search(r"exact Shapley (\d\.\d+), one seed's leave-one-out (\d\.\d+)", line)
            r["shapley_names_author"], r["loo_names_author"] = float(m.group(1)), [float(m.group(2))]
            m = re.search(r"one fresh leave-one-out run (\d\.\d+), all (\d+) averaged (\d\.\d+)", line)
            if m:
                fresh = r.setdefault("loo_fresh_runs", {"by_runs_averaged": {}})
                fresh["names_author_one_run"], fresh["runs"], fresh["names_author_all_runs"] = (
                    float(m.group(1)), int(m.group(2)), float(m.group(3)))
            continue
        m = re.match(r"  (equal split|pay-by-volume|leave-one-out, one seed|exact Shapley, one seed)\s+([\d., ]+)", line)
        if m:
            key = {"equal split": "equal_split", "pay-by-volume": "pay_by_volume", "leave-one-out, one seed": "loo_one_seed",
                   "exact Shapley, one seed": "exact_shapley_one_seed"}[m.group(1)]
            values = numbers(m.group(2))
            r[key] = values if key in ("loo_one_seed", "exact_shapley_one_seed") else values[0]
            continue
        m = re.match(r"  leave-one-out,\s+(\d+) fresh runs\s+(\d\.\d+)\s+\((.*); (\d+) models\)", line)
        if m:
            fresh = r.setdefault("loo_fresh_runs", {"by_runs_averaged": {}})
            size, note = int(m.group(1)), m.group(3)
            span = re.search(r"95% (?:of subsets )?(\d\.\d+) to (\d\.\d+)", note)
            beats = re.search(r"beats equal split (\d+)%", note)
            fresh["by_runs_averaged"][size] = {"mean": float(m.group(2)), "low": float(span.group(1)) if span else None,
                                               "high": float(span.group(2)) if span else None,
                                               "beats_equal_split": int(beats.group(1)) / 100 if beats else None}
            fresh["models_per_run"] = int(m.group(4)) // size
            continue
        m = re.match(r"  Monte Carlo Shapley,\s+(\d+) models\s+(\d\.\d+)\s+\(used (\d+) on average\)", line)
        if m:
            mc = r["monte_carlo"]
            mc["budget"].append(int(m.group(1)))
            mc["misallocated"].append(float(m.group(2)))
            mc["models_used"].append(float(m.group(3)))
            continue
        if line.strip() == "exact Shapley":
            table = r["shapley_credit_by_text_author"] = []
            continue
        if re.match(r"  leave-one-out, \d+ fresh runs averaged$", line):
            table = r.setdefault("loo_fresh_runs", {"by_runs_averaged": {}})["credit_by_text_author"] = []
            continue
        if table is not None and names and line[2:14].strip() in names and len(table) < len(names):
            values = numbers(line[14:])
            if len(values) == len(names):
                table.append([v / 1000 for v in values])
    return {"authors": names, "results": results}


def load(path):
    text = open(path).read()
    if text.lstrip().startswith("{"):
        data = json.loads(text)
        for r in data["results"]:
            fresh = r.get("loo_fresh_runs")
            if fresh:
                fresh["by_runs_averaged"] = {int(k): v for k, v in fresh["by_runs_averaged"].items()}
        return data, "json"
    return parse_text(text), "text"


def derive(r, names):
    """One section -> {row name: text}. The rows match REPORT's keys."""
    n, out = len(names), {}
    fresh, mc = r.get("loo_fresh_runs"), r["monte_carlo"]
    per_run = fresh["models_per_run"] if fresh else n + 1
    out["models per leave-one-out run"] = str(per_run)
    out["equal split"] = f"{r['equal_split']:.3f}"
    out["pay-by-volume"] = f"{r['pay_by_volume']:.3f}"
    if r.get("exact_shapley_one_seed"):
        v = r["exact_shapley_one_seed"]
        out["exact Shapley, one run against the others"] = f"{sum(v) / len(v):.3f}"
    out["leave-one-out, one full run"] = ", ".join(f"{v:.3f}" for v in r["loo_one_seed"])
    out["one full run and Monte Carlo are graded against"] = ("the other seed(s)" if r.get("truth_from_separate_runs")
                                                             else "the same seed (flattered)")
    if fresh:
        rows = fresh["by_runs_averaged"]
        for size, label in ((1, "1 fresh run"), (10, "10 fresh runs"), (20, "20 fresh runs"), (50, "50 fresh runs")):
            if size in rows:
                out[f"leave-one-out, {label}"] = f"{rows[size]['mean']:.3f}"
        last = rows[fresh["runs"]]
        span = f"; {last['low']:.3f} to {last['high']:.3f}" if last.get("low") is not None else ""
        out["leave-one-out, all fresh runs"] = f"{last['mean']:.3f} ({fresh['runs']} runs{span})"
    for times in (1, 12, 20, 40):
        if times * per_run in mc["budget"]:
            i = mc["budget"].index(times * per_run)
            key = "Monte Carlo Shapley, 1 x leave-one-out's models" if times == 1 else f"Monte Carlo Shapley, {times} x"
            out[key] = f"{mc['misallocated'][i]:.3f}"
    out["names the text's author: exact Shapley"] = f"{r['shapley_names_author']:.2f}"
    if fresh:
        out["names the text's author: one leave-one-out run"] = f"{fresh['names_author_one_run']:.2f}"
        out["names the text's author: averaged leave-one-out"] = f"{fresh['names_author_all_runs']:.2f}"
    for who in ("shakespeare", "whitman"):
        if who in names:
            out[f"Shapley share of {who.capitalize()}"] = f"{r['shapley_shares'][names.index(who)]:.3f}"
    if not fresh or "credit_by_text_author" not in fresh or "shapley_credit_by_text_author" not in r:
        return out
    exact, loo = r["shapley_credit_by_text_author"], fresh["credit_by_text_author"]
    if len(exact) != n or len(loo) != n:
        out["credit tables"] = "incomplete in this summary"
        return out
    total = lambda table: [sum(row) for row in table]
    s_exact, s_loo = shares(total(exact)), shares(total(loo))
    drift = max(abs(a - b) for a, b in zip(s_exact, r["shapley_shares"]))
    if drift > 0.01:
        out["credit tables"] = f"shares from the table differ from the printed shares by up to {drift:.3f}"
    for group, members in GROUPS.items():
        ix = [names.index(m) for m in members if m in names]
        if ix:
            a, b = sum(s_loo[i] for i in ix), sum(s_exact[i] for i in ix)
            out[f"group ratio, {group}"] = f"{a / b:.2f}" if b > 0 else f"- (Shapley share 0, leave-one-out {a:.3f})"
    if r["texts"] != n:
        return out
    own = lambda table: [table[i][i] for i in range(n)]
    other = lambda table: [sum(table[i]) - table[i][i] for i in range(n)]
    ix = [names.index(m) for m in GROUPS["Brontes"] if m in names]
    if ix:
        part = sum(other(exact)[i] for i in ix) / sum(total(exact)[i] for i in ix)
        out["Brontes: part of Shapley credit earned on other texts"] = f"{part:.2f}"
    out["leave-one-out's own-text credit / Shapley's"] = f"{sum(own(loo)) / sum(own(exact)):.2f}"
    add = lambda a, b: [x + y for x, y in zip(a, b)]
    out["swap: leave-one-out own + Shapley other"] = f"{misallocated(add(own(loo), other(exact)), total(exact)):.3f}"
    out["swap: Shapley own + leave-one-out other"] = f"{misallocated(add(own(exact), other(loo)), total(exact)):.3f}"
    return out


def own_other(r, names):
    """Lines of the per-author table: own-text and other-text credit, exact Shapley and averaged leave-one-out."""
    exact, loo = r["shapley_credit_by_text_author"], r["loo_fresh_runs"]["credit_by_text_author"]
    lines = [f"  {'author':<12}{'Shapley own':>12}{'other':>9}{'LOO own':>10}{'other':>9}{'Shapley share':>15}{'LOO share':>11}"]
    s_exact, s_loo = shares([sum(row) for row in exact]), shares([sum(row) for row in loo])
    for i, a in enumerate(names):
        lines.append(f"  {a:<12}{1000 * exact[i][i]:>+12.1f}{1000 * (sum(exact[i]) - exact[i][i]):>+9.1f}"
                     f"{1000 * loo[i][i]:>+10.1f}{1000 * (sum(loo[i]) - loo[i][i]):>+9.1f}{s_exact[i]:>15.3f}{s_loo[i]:>11.3f}")
    return lines


def check(json_path, text_path):
    """Every number the text carries must be the JSON's number at the printed precision."""
    (a, kind_a), (b, kind_b) = load(json_path), load(text_path)
    if (kind_a, kind_b) != ("json", "text"):
        raise SystemExit("--check needs the summary.json first and the printed text second")
    bad, count = [], 0

    def same(where, x, y, tolerance):
        nonlocal count
        if x is None and y is None:
            return
        count += 1
        if x is None or y is None or abs(x - y) > tolerance:
            bad.append(f"{where}: json {x}, text {y}")

    if a["authors"] != b["authors"]:
        bad.append(f"authors: json {a['authors']}, text {b['authors']}")
    if len(a["results"]) != len(b["results"]):
        bad.append(f"sections: json {len(a['results'])}, text {len(b['results'])}")
    for ra, rb in zip(a["results"], b["results"]):
        w = ra["utility"]
        if ra["utility"] != rb["utility"] or ra["texts"] != rb["texts"] or ra["seeds"] != rb["seeds"]:
            bad.append(f"{w}: heading differs")
        if ra["truth_from_separate_runs"] != rb.get("truth_from_separate_runs"):
            bad.append(f"{w}: the 'graded against' line does not fit the JSON")
        for key in ("equal_split", "pay_by_volume", "shapley_names_author"):
            same(f"{w} {key}", ra[key], rb.get(key), 0.00051)
        for key in ("shapley_shares", "volume_shares"):
            for i, v in enumerate(ra[key]):
                same(f"{w} {key}[{i}]", v, rb[key][i] if i < len(rb.get(key, [])) else None, 0.00051)
        for i, v in enumerate(ra["loo_one_seed"]):
            same(f"{w} loo_one_seed[{i}]", v, rb["loo_one_seed"][i] if i < len(rb.get("loo_one_seed", [])) else None, 0.00051)
        if ra.get("exact_shapley_one_seed"):
            printed = rb.get("exact_shapley_one_seed") or []
            for i, v in enumerate(ra["exact_shapley_one_seed"][:len(printed)] if printed else ra["exact_shapley_one_seed"][:1]):
                same(f"{w} exact_shapley_one_seed[{i}]", v, printed[i] if i < len(printed) else None, 0.00051)
        same(f"{w} loo_names_author", sum(ra["loo_names_author"]) / len(ra["loo_names_author"]),
             (rb.get("loo_names_author") or [None])[0], 0.00051)
        for i, budget in enumerate(ra["monte_carlo"]["budget"]):
            mb = rb["monte_carlo"]
            j = mb["budget"].index(budget) if budget in mb["budget"] else None
            same(f"{w} Monte Carlo {budget}", ra["monte_carlo"]["misallocated"][i], mb["misallocated"][j] if j is not None else None, 0.00051)
            same(f"{w} Monte Carlo {budget} used", ra["monte_carlo"]["models_used"][i], mb["models_used"][j] if j is not None else None, 0.51)
        for name, ta, tb in (("Shapley table", ra["shapley_credit_by_text_author"], rb.get("shapley_credit_by_text_author") or []),):
            for i, row in enumerate(ta):
                for j, v in enumerate(row):
                    same(f"{w} {name}[{i}][{j}]", v, tb[i][j] if i < len(tb) and j < len(tb[i]) else None, 0.000051)
        fa, fb = ra.get("loo_fresh_runs"), rb.get("loo_fresh_runs")
        if bool(fa) != bool(fb):
            bad.append(f"{w}: fresh leave-one-out runs in only one of the two")
        if fa and fb:
            for key in ("runs", "models_per_run", "names_author_one_run", "names_author_all_runs"):
                same(f"{w} {key}", fa[key], fb.get(key), 0.00051)
            for i, v in enumerate(fa["shares_all_runs"]):
                same(f"{w} leave-one-out shares[{i}]", v, fb["shares_all_runs"][i] if i < len(fb.get("shares_all_runs", [])) else None, 0.00051)
            for size, row in fa["by_runs_averaged"].items():
                other = fb["by_runs_averaged"].get(size, {})
                same(f"{w} leave-one-out {size} runs", row["mean"], other.get("mean"), 0.00051)
                same(f"{w} leave-one-out {size} runs low", row["low"], other.get("low"), 0.00051)
                same(f"{w} leave-one-out {size} runs high", row["high"], other.get("high"), 0.00051)
                same(f"{w} leave-one-out {size} runs beats", row["beats_equal_split"], other.get("beats_equal_split"), 0.0051)
            ta, tb = fa["credit_by_text_author"], fb.get("credit_by_text_author") or []
            for i, row in enumerate(ta):
                for j, v in enumerate(row):
                    same(f"{w} leave-one-out table[{i}][{j}]", v, tb[i][j] if i < len(tb) and j < len(tb[i]) else None, 0.000051)
    if bad:
        print(f"CHECK FAILED: {len(bad)} of {count} numbers differ")
        for line in bad[:40]:
            print("  " + line)
        raise SystemExit(1)
    print(f"check passed: the text carries the JSON's numbers ({count} compared)")


def main():
    args = sys.argv[1:]
    if args[:1] == ["--check"]:
        return check(args[1], args[2])
    section = "held-out text"
    if "--section" in args:
        i = args.index("--section")
        section = args[i + 1]
        del args[i:i + 2]
    columns, tables = [("report", REPORT)], []
    for arg in args:
        label, path = arg.split("=", 1)
        data, kind = load(path)
        found = [r for r in data["results"] if r["utility"] == section]
        if not found:
            raise SystemExit(f"{path}: no section '{section}'; it has {[r['utility'] for r in data['results']]}")
        columns.append((label, derive(found[0], data["authors"])))
        if found[0].get("loo_fresh_runs", {}).get("credit_by_text_author") and found[0]["texts"] == len(data["authors"]):
            tables.append((label, own_other(found[0], data["authors"])))
        print(f"{label}: {path} ({kind}), {len(data['authors'])} authors, {found[0]['seeds']} seed(s), "
              f"{found[0].get('loo_fresh_runs', {}).get('runs', 0)} fresh leave-one-out runs")
    print(f"\nsection: {section}. Misallocated revenue against exact Shapley unless the row says otherwise.")
    print("The report column: 0.8M model, 64 context, 12 authors (Austen in two halves), 11 full runs, 200 fresh runs.")
    rows = list(REPORT) + [k for _, c in columns[1:] for k in c if k not in REPORT]
    rows = list(dict.fromkeys(rows))
    width = [max(len(label), max((len(c.get(k, "")) for k in rows), default=0)) for label, c in columns]
    print(f"{'':<54}" + "  ".join(f"{label:>{w}}" for (label, _), w in zip(columns, width)))
    for k in rows:
        print(f"{k:<54}" + "  ".join(f"{c.get(k, ''):>{w}}" for (_, c), w in zip(columns, width)))
    for label, lines in tables:
        print(f"\n{label}: credit on the author's own text and summed over the other texts, in 0.001 nats per character")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
