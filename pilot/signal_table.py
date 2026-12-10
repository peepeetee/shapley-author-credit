"""One table from the author-signal logs in a folder (every number is read from the logs, none is typed).

    python signal_table.py results/stage5-author-signal-test > summary-table.txt
"""
import re
import sys
from pathlib import Path

ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+(real text|generated, T=[\d.]+)\s+" + r"\s+".join([r"([\d.]+)"] * 7) + r"\s*$")
ORDER = ["0.8M-ctx64", "0.8M-ctx256", "3M-ctx256", "10M-ctx256", "3M-ctx256-steps2000"]


def read(path):
    text = path.read_text()
    config = re.search(r"CONFIG (.*)", text).group(1)
    get = lambda pattern: (re.search(pattern, text) or [None, "?"])[1]
    rows = {}
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            rows[(int(m[1]), int(m[2]), m[3])] = [float(v) for v in m.groups()[3:]]
    per_author = re.search(r"Per author.*?\n(.*?)\n(.*?real text)\n(.*?generated, T=0.7)\n", text, re.S)
    return {"params": get(r"params=([\d.]+M)"), "ctx": get(r"ctx=(\d+)"), "steps": get(r"fine-tune steps=(\d+)"),
            "base_own": get(r"base model loss \(nats/char\): ([\d.]+)"), "base_authors": get(r", ([\d.]+) on the authors' held-out text"),
            "out_loss": get(r"output model loss on the authors' held-out text: ([\d.]+)"),
            "speed": re.findall(r"at once: ([\d.]+) s per model", text), "rows": rows, "per_author": per_author, "config": config}


def cell(stage, key, column):
    row = stage["rows"].get(key)
    return f"{row[column]:.3f}" if row else "  -  "


folder = Path(sys.argv[1])
stages = {name: read(folder / f"{name}.txt") for name in ORDER if (folder / f"{name}.txt").exists()}
print("Author-signal test, all stages (Mac, Dec 9, 2026). Every number below is read by signal_table.py from the stage logs")
print("in this folder. 11 authors, 40 prompts per author (440 texts per row), chance = 0.091.")
print('"alone"   = the prompt\'s author is the one whose own model (base + that author) gains most on the text.')
print('"last-in" = the prompt\'s author is the one whose removal from the all-author model costs most (2-run average).')
print()
print(f"{'stage':<22}{'params':>7}{'ctx':>5}{'steps':>6}{'base loss':>10}{'authors':>8}{'output model':>13}{'s/tune':>11}")
for name, s in stages.items():
    speed = "-".join(sorted(set(s["speed"]), key=float)[::max(1, len(set(s["speed"])) - 1)]) if s["speed"] else "?"
    print(f"{name:<22}{s['params']:>7}{s['ctx']:>5}{s['steps']:>6}{s['base_own']:>10}{s['base_authors']:>8}{s['out_loss']:>13}{speed:>11}")
print('("base loss" = nats per character on the base model\'s own books; "authors" = the base model on the 11 authors\' held-out')
print(' text; "output model" = the all-author model on that text; "s/tune" = seconds per fine-tuned model.)')
for title, column in (("alone", 0), ("last-in", 3)):
    print(f"\nHow often the prompt's author is named, {title}:")
    keys = [(32, 32, "real text"), (32, 128, "real text"), (128, 128, "real text"),
            (32, 32, "generated, T=0.7"), (128, 128, "generated, T=0.7"), (192, 64, "generated, T=0.7"),
            (32, 32, "generated, T=1.0"), (128, 128, "generated, T=1.0")]
    print(f"{'stage':<22}" + "".join(f"{('real ' if k[2] == 'real text' else 'gen ' + k[2][-3:] + ' ') + str(k[0]) + '+' + str(k[1]):>17}" for k in keys)
          + f"{'gen min-max':>15}")
    for name, s in stages.items():
        gen = [r[column] for k, r in s["rows"].items() if k[2] != "real text"]
        print(f"{name:<22}" + "".join(f"{cell(s, k, column):>17}" for k in keys) + f"{min(gen):>9.3f}-{max(gen):.3f}")
print("\n(Columns are prompt+continuation in characters; real = the real text that follows the prompt; gen 0.7 / 1.0 = the")
print(" all-author model's continuation at that temperature; gen min-max = over every generated row of the stage's table.)")
print("\nPer author, alone, prompt and continuation of half the context each (real text / generated at T=0.7):")
for name, s in stages.items():
    if s["per_author"]:
        print(f"  {name}")
        for line in s["per_author"].groups():
            print("   " + line)
