"""The coalition run for the bigger-model rerun (Dec 9, 2026). It is coalitions.py with three changes.

1. Several sets of outputs instead of one. A set "P+K@T" is a P-character prompt from each author's held-out
   text plus the all-author model's K-character continuation, sampled at temperature T. "32+32@0.7" is the
   old study's kind of output; "128+128@0.7" gives the model room to pick up the prompt's author.
2. The tables are saved after every chunk of coalitions, and a rerun picks up at the next chunk, so a stopped
   run loses at most one chunk. Each chunk draws its batches from its own seed, which is what allows this.
3. The gain on held-out text is kept for every window as well as per author.

    CREDIT_LAYERS=6 CREDIT_HEADS=6 CREDIT_DIM=192 CREDIT_CTX=256 python rerun.py data11.pt runs/NAME \
        --base runs/3M-ctx256-11a/base.pt --sets 32+32@0.7,128+128@0.7 --seeds 2 --at-once 16 --device mps

Files in the run folder (base.pt and full.pt as in coalitions.py):
  outputs.pt   {"sets": {name: {"outputs", "prompt", "continuation", "temperature"}}, "prompt_author", "authors"}
  utility.pt   {"utility": {name: [seed, coalition, output]}, "held_out": [seed, coalition, author],
                "held_windows": [seed, coalition, window], "window_author", "done": coalitions finished per seed,
                "authors", "steps", "at_once", "seed_offset"}
               Row 0 of every table is the base model, so it is 0. Rows past "done" are still 0.
  log.txt      one line per chunk

    python rerun.py data11.pt runs/NAME --view 128+128@0.7
writes runs/NAME/view-128+128@0.7/ in coalitions.py's own format (that set as "the outputs", finished seeds only).
"""
import argparse
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import coalitions as C
from model import CTX, BatchedTinyGPT, TinyGPT, copy_into_batch


def parse_sets(text):
    sets = []
    for name in text.split(","):
        lengths, temperature = name.split("@")
        prompt, continuation = (int(v) for v in lengths.split("+"))
        if prompt + continuation > CTX:
            raise SystemExit(f"{name}: prompt plus continuation is longer than the {CTX}-character context")
        sets.append((name, prompt, continuation, float(temperature)))
    if len({s[0] for s in sets}) != len(sets):
        raise SystemExit("an output set is listed twice")
    return sets


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def generate(model, prompts, n_new, generator, temperature, device):
    """coalitions.generate with the continuation length as an argument (prompt + n_new never exceeds CTX)."""
    x = prompts.long()
    for step in range(n_new):
        probs = F.softmax(model(x[None])[0, :, -1] / temperature, -1)
        x = torch.cat([x, torch.multinomial(probs, 1, generator=generator)], 1)
        if step % 8 == 0:
            sync(device)
    return x


@torch.no_grad()
def char_scores(model, sequences, first, device, at_once=32):
    """Mean log-likelihood per character, from character `first` on, of each sequence under each model.

    Returns (models, sequences). first = the prompt length scores a continuation only, as coalitions.score does;
    first = 1 scores every character that has a context, as coalitions.score_by_author does."""
    n, parts = model.head.shape[0], []
    for i in range(0, len(sequences), at_once):
        x = sequences[i:i + at_once].long()[None].expand(n, -1, -1)
        logp = F.log_softmax(model(x[..., :-1]), -1).gather(-1, x[..., 1:, None]).squeeze(-1)
        parts.append(logp[..., first - 1:].mean(-1))
        sync(device)
    return torch.cat(parts, 1)


def make_outputs(base, data, names, sampler, sets, args, device, run):
    full = (1 << len(names)) - 1
    generator = torch.Generator(device=device).manual_seed(12345 + args.seed_offset)
    if (run / "full.pt").exists():
        full_model = BatchedTinyGPT(1).to(device)
        full_model.load_state_dict(torch.load(run / "full.pt", map_location=device))
    else:
        full_model = C.fine_tune(base, [full], sampler, args.steps, generator, device)
        torch.save(full_model.state_dict(), run / "full.pt")
    saved, prompt_author = {}, [a for a in range(len(names)) for _ in range(args.per_author)]
    for s, (name, prompt, continuation, temperature) in enumerate(sets):
        prompts = []
        for a, author in enumerate(names):
            held = data["held_out"][author].long()
            pick = torch.Generator().manual_seed(7000 + 100 * s + a)
            starts = torch.randint(len(held) - prompt, (args.per_author,), generator=pick)
            prompts.append(held[starts[:, None] + torch.arange(prompt)])
        generator = torch.Generator(device=device).manual_seed(12345 + args.seed_offset + 1000 * (s + 1))
        prompts = torch.cat(prompts).to(device)
        outputs = torch.cat([generate(full_model, prompts[i:i + 40], continuation, generator, temperature, device)
                             for i in range(0, len(prompts), 40)])  # 40 at a time keeps GPU memory small
        saved[name] = {"outputs": outputs.cpu(), "prompt": prompt, "continuation": continuation,
                       "temperature": temperature}
    return {"sets": saved, "prompt_author": prompt_author, "authors": names}


def save(state, path):
    torch.save(state, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)  # a stop in the middle of a save leaves the last good file


def view(run, name):
    """One output set, in the files coalitions.py writes, with only the seeds that are finished."""
    outputs, state = torch.load(run / "outputs.pt"), torch.load(run / "utility.pt")
    n = len(state["authors"])
    finished = [s for s, done in enumerate(state["done"]) if done == (1 << n) - 1]
    target = run / f"view-{name}"
    target.mkdir(exist_ok=True)
    torch.save({"outputs": outputs["sets"][name]["outputs"], "prompt_author": outputs["prompt_author"],
                "authors": outputs["authors"], "prompt": outputs["sets"][name]["prompt"]}, target / "outputs.pt")
    torch.save({"utility": state["utility"][name][finished], "held_out": state["held_out"][finished],
                "authors": state["authors"], "steps": state["steps"]}, target / "utility.pt")
    for file in ("base.pt", "full.pt"):
        shutil.copyfile(run / file, target / file)
    print(f"wrote {target}: {len(finished)} finished seeds, prompt length {outputs['sets'][name]['prompt']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--authors", type=int, help="use only the first N authors")
    p.add_argument("--sets", default="32+32@0.7,128+128@0.7", help="output sets, as prompt+continuation@temperature")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--steps", type=int, default=500, help="fine-tuning steps per coalition")
    p.add_argument("--base", help="an existing base.pt to copy into a new run folder")
    p.add_argument("--full", help="an existing full.pt (the model that writes the outputs) to copy into a new run folder")
    p.add_argument("--base-steps", type=int, default=20000)
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--at-once", type=int, default=16, help="coalitions trained together on the GPU")
    p.add_argument("--per-author", type=int, default=40, help="outputs prompted from each author, per set")
    p.add_argument("--stop-after", type=int, help="stop after this many chunks (for testing the restart)")
    p.add_argument("--view", help="write one output set in coalitions.py's format, and stop")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run, device = Path(args.run), args.device
    if args.view:
        return view(run, args.view)

    data = torch.load(args.data)
    names = data["authors"][: args.authors]
    n, sets = len(names), parse_sets(args.sets)
    run.mkdir(parents=True, exist_ok=True)

    def log(line):
        print(line, flush=True)
        with open(run / "log.txt", "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")

    for given, file in ((args.base, "base.pt"), (args.full, "full.pt")):
        if given and not (run / file).exists():
            shutil.copyfile(given, run / file)
    base = TinyGPT().to(device)
    if (run / "base.pt").exists():
        base.load_state_dict(torch.load(run / "base.pt", map_location=device))
    else:
        start = time.time()
        base = C.train_base(data["base"], args.base_steps, device, seed=args.base_seed)
        torch.save(base.state_dict(), run / "base.pt")
        log(f"base model: {args.base_steps} steps in {time.time() - start:.0f} s")

    sampler = C.CoalitionSampler([data["train"][a] for a in names], device)
    if not (run / "outputs.pt").exists():
        save(make_outputs(base, data, names, sampler, sets, args, device, run), run / "outputs.pt")
    saved = torch.load(run / "outputs.pt")
    if saved["authors"] != names or list(saved["sets"]) != [s[0] for s in sets]:
        raise SystemExit(f"{run} was made for other authors or other output sets; use a new run folder")
    outputs = {name: (saved["sets"][name]["outputs"].to(device), saved["sets"][name]["prompt"]) for name in saved["sets"]}

    single = BatchedTinyGPT(1).to(device)
    copy_into_batch(single, 0, base)
    windows, owner = C.held_out_windows(data, names, device)
    base_score = {name: char_scores(single, o, first, device)[0] for name, (o, first) in outputs.items()}
    base_windows = char_scores(single, windows, 1, device)[0]

    size, masks = 1 << n, list(range(1, 1 << n))
    if (run / "utility.pt").exists():
        state = torch.load(run / "utility.pt")
        for key, value in (("authors", names), ("steps", args.steps), ("at_once", args.at_once),
                           ("seed_offset", args.seed_offset)):
            if state[key] != value:
                raise SystemExit(f"{run}/utility.pt was made with {key} = {state[key]}, not {value}")
    else:
        state = {"utility": {name: torch.zeros(0, size, len(o)) for name, (o, _) in outputs.items()},
                 "held_out": torch.zeros(0, size, n), "held_windows": torch.zeros(0, size, len(windows)),
                 "window_author": owner.cpu(), "done": [], "authors": names, "steps": args.steps,
                 "at_once": args.at_once, "seed_offset": args.seed_offset}
    while len(state["done"]) < args.seeds:  # room for the seeds asked for
        for name in state["utility"]:
            state["utility"][name] = torch.cat([state["utility"][name], torch.zeros(1, size, state["utility"][name].shape[2])])
        state["held_out"] = torch.cat([state["held_out"], torch.zeros(1, size, n)])
        state["held_windows"] = torch.cat([state["held_windows"], torch.zeros(1, size, len(windows))])
        state["done"].append(0)

    log(f"{n} authors, {len(masks)} coalitions, sets {', '.join(outputs)}, {args.per_author} outputs per author; "
        f"done so far: {state['done']}")
    chunks_run = 0
    for seed in range(args.seeds):
        start, at_start = time.time(), state["done"][seed]
        for i in range(state["done"][seed], len(masks), args.at_once):
            chunk = masks[i:i + args.at_once]
            generator = torch.Generator(device=device).manual_seed(1_000_003 * (seed + args.seed_offset) + i)
            model = C.fine_tune(base, chunk, sampler, args.steps, generator, device)
            for name, (o, first) in outputs.items():
                state["utility"][name][seed, chunk] = (char_scores(model, o, first, device) - base_score[name]).cpu()
            gains = (char_scores(model, windows, 1, device) - base_windows).cpu()
            state["held_windows"][seed, chunk] = gains
            state["held_out"][seed, chunk] = torch.stack([gains[:, owner.cpu() == a].mean(1) for a in range(n)], 1)
            state["done"][seed] = i + len(chunk)
            del model
            save(state, run / "utility.pt")
            rate = (time.time() - start) / (state["done"][seed] - at_start)
            log(f"seed {seed}: {state['done'][seed]}/{len(masks)} coalitions, {rate:.2f} s each, "
                f"{(len(masks) - state['done'][seed]) * rate / 3600:.2f} h left in this seed")
            chunks_run += 1
            if args.stop_after and chunks_run >= args.stop_after:
                return log("stopped early, as asked")
        if state["done"][seed] > at_start:
            log(f"seed {seed} finished")


if __name__ == "__main__":
    main()
