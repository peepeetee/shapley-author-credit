"""Fresh leave-one-out runs for a rerun.py run folder (Dec 9, 2026). It is loo_runs.py for the new tables.

Each run fine-tunes the all-author model and the n leave-one-out models from the shared base model, with its own
batches (seed 5,000,000 + run, which no coalition chunk uses), and scores every output set and every held-out
window as rerun.py does. A run is saved as soon as it ends, and a rerun adds runs to the ones already there.

    python loo_rerun.py data11.pt runs/NAME --runs 50 --device mps

--at-once caps how many of a run's 1 + n models train together (default: all of them). A run is split into chunks
of that size; the first chunk keeps the seed above and a chunk starting at model i uses seed + 100,000 * i.

run/loo_runs.pt: {"utility": {set: [run, 1 + n, output]}, "held_windows": [run, 1 + n, window], "window_author",
                  "authors", "steps"}; row 0 is the all-author model and row 1 + i the model without author i.
"""
import argparse
import time
from pathlib import Path

import torch

import coalitions as C
from model import BatchedTinyGPT, TinyGPT, copy_into_batch
from rerun import char_scores, save


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--at-once", type=int, default=0, help="models trained together; 0 means all 1 + n")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device, run = args.device, Path(args.run)
    data, saved = torch.load(args.data), torch.load(run / "outputs.pt")
    names = saved["authors"]
    n, steps = len(names), torch.load(run / "utility.pt")["steps"]
    full = (1 << n) - 1
    masks = [full] + [full ^ (1 << i) for i in range(n)]

    base = TinyGPT().to(device)
    base.load_state_dict(torch.load(run / "base.pt", map_location=device))
    single = BatchedTinyGPT(1).to(device)
    copy_into_batch(single, 0, base)
    outputs = {name: (s["outputs"].to(device), s["prompt"]) for name, s in saved["sets"].items()}
    windows, owner = C.held_out_windows(data, names, device)
    base_score = {name: char_scores(single, o, first, device)[0] for name, (o, first) in outputs.items()}
    base_windows = char_scores(single, windows, 1, device)[0]
    sampler = C.CoalitionSampler([data["train"][a] for a in names], device)

    file = run / "loo_runs.pt"
    if file.exists():
        state = torch.load(file)
    else:
        state = {"utility": {name: torch.zeros(0, n + 1, len(o)) for name, (o, _) in outputs.items()},
                 "held_windows": torch.zeros(0, n + 1, len(windows)), "window_author": owner.cpu(),
                 "authors": names, "steps": steps}
    for r in range(len(state["held_windows"]), args.runs):
        start = time.time()
        at_once = args.at_once or len(masks)
        rows = {name: [] for name in outputs}
        window_rows = []
        for i in range(0, len(masks), at_once):
            generator = torch.Generator(device=device).manual_seed(5_000_000 + r + 100_000 * i)
            model = C.fine_tune(base, masks[i:i + at_once], sampler, steps, generator, device)
            for name, (o, first) in outputs.items():
                rows[name].append((char_scores(model, o, first, device) - base_score[name]).cpu())
            window_rows.append((char_scores(model, windows, 1, device) - base_windows).cpu())
            del model
        for name in outputs:
            state["utility"][name] = torch.cat([state["utility"][name], torch.cat(rows[name])[None]])
        state["held_windows"] = torch.cat([state["held_windows"], torch.cat(window_rows)[None]])
        save(state, file)
        line = f"leave-one-out run {r}: {time.time() - start:.0f} s"
        print(line, flush=True)
        with open(run / "log.txt", "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")


if __name__ == "__main__":
    main()
