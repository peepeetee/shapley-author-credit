"""Train the base model and every coalition's model, and score outputs into a utility table for credit.py.

    python coalitions.py data.pt run                 # all authors in data.pt (books.py makes it), 6 seeds
    python coalitions.py data.pt run --authors 8     # only the first 8 authors: 255 coalitions

Each stage is saved in the run folder, and a rerun skips what is already there:
  base.pt      the base model, trained on the base books only
  outputs.pt   the outputs to credit: prompts from each author's held-out text, continued by the model
               fine-tuned on all authors (saved as full.pt)
  utility.pt   utility[seed, coalition, output]: an output's mean log-likelihood per generated character under
               the coalition's model minus under the base model. Coalition 0 is the base model, so its row is 0.
               It also holds held_out[seed, coalition, author], the same gain on each author's held-out text:
               the second utility, and (for one-author coalitions) the cross-perplexity overlap check.

Every coalition starts from the same base model, so seeds differ only in which text windows each step draws.
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import BATCH, CTX, VOCAB, BatchedTinyGPT, TinyGPT, copy_into_batch

PROMPT, CONTINUATION = 32, 32  # an output is a 32-character prompt plus the model's 32-character continuation


def train_base(text, steps, device, seed=0, lr=1e-3):
    torch.manual_seed(seed)
    model = TinyGPT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    data = text.to(device)  # kept as bytes on the GPU; only each batch is widened
    generator = torch.Generator(device=device).manual_seed(seed)
    for step in range(steps):
        if device == "mps" and step % 100 == 0:
            torch.mps.synchronize()  # without a sync, MPS's command buffer grows until Metal aborts (~3,000 steps)
        starts = torch.randint(len(data) - CTX - 1, (BATCH,), generator=generator, device=device)
        batch = data[starts[:, None] + torch.arange(CTX + 1, device=device)].long()
        loss = F.cross_entropy(model(batch[:, :-1]).reshape(-1, VOCAB), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


class CoalitionSampler:
    """Draws each model's training windows uniformly from its coalition's text (all its authors' books)."""

    def __init__(self, texts, device):
        lengths = torch.tensor([len(t) for t in texts])
        self.text = torch.cat(list(texts)).to(device)  # bytes; each batch is widened to long
        self.starts = (torch.cumsum(lengths, 0) - lengths).to(device)
        self.room = (lengths - CTX - 1).clamp(min=1).float().to(device)  # window start positions per author
        self.device = device

    def __call__(self, masks, generator):
        bits = torch.arange(len(self.room), device=self.device)
        members = (torch.tensor(masks, device=self.device)[:, None] >> bits & 1).float()
        authors = torch.multinomial(members * self.room, BATCH, replacement=True, generator=generator)
        offsets = (torch.rand(authors.shape, generator=generator, device=self.device) * self.room[authors]).long()
        starts = self.starts[authors] + offsets
        return self.text[starts[..., None] + torch.arange(CTX + 1, device=self.device)].long()  # (models, BATCH, CTX+1)


def fine_tune(base, masks, sampler, steps, generator, device, lr=1e-3):
    """Fine-tune one copy of the base model per coalition in `masks`, all at once."""
    model = BatchedTinyGPT(len(masks)).to(device)
    for i in range(len(masks)):
        copy_into_batch(model, i, base)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        if device == "mps" and step % 100 == 0:
            torch.mps.synchronize()  # see train_base
        batch = sampler(masks, generator)
        losses = F.cross_entropy(model(batch[..., :-1]).reshape(-1, VOCAB), batch[..., 1:].reshape(-1),
                                 reduction="none")
        loss = losses.view(len(masks), -1).mean(1).sum()  # each model gets the gradient it would get alone
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def score(model, outputs):
    """Mean log-likelihood per continuation character of each output under each model: (models, outputs)."""
    n = model.head.shape[0]
    x = outputs.long()[None].expand(n, -1, -1)
    logp = F.log_softmax(model(x[..., :-1]), -1).gather(-1, x[..., 1:, None]).squeeze(-1)
    return logp[..., PROMPT - 1:].mean(-1)


@torch.no_grad()
def score_by_author(model, windows, owner, n_authors, at_once=128):
    """Mean log-likelihood per character of each author's held-out windows under each model: (models, authors)."""
    n = model.head.shape[0]
    parts = []
    for i in range(0, len(windows), at_once):
        x = windows[i:i + at_once].long()[None].expand(n, -1, -1)
        parts.append(F.log_softmax(model(x[..., :-1]), -1).gather(-1, x[..., 1:, None]).squeeze(-1).mean(-1))
    scores = torch.cat(parts, 1)
    return torch.stack([scores[:, owner == a].mean(1) for a in range(n_authors)], 1)


def held_out_windows(data, names, device, per_author=32):
    """Fixed text windows from each author's held-out text, and which author each came from."""
    windows, owner = [], []
    for a, name in enumerate(names):
        held = data["held_out"][name].long()
        starts = torch.randint(len(held) - CTX - 1, (per_author,), generator=torch.Generator().manual_seed(1000 + a))
        windows.append(held[starts[:, None] + torch.arange(CTX + 1)])
        owner += [a] * per_author
    return torch.cat(windows).to(device), torch.tensor(owner, device=device)


@torch.no_grad()
def generate(model, prompts, generator, temperature=1.0):
    """Continue each prompt by CONTINUATION characters, sampling from a one-model BatchedTinyGPT."""
    x = prompts.long()
    for _ in range(CONTINUATION):
        probs = F.softmax(model(x[None, :, -CTX:])[0, :, -1] / temperature, -1)
        x = torch.cat([x, torch.multinomial(probs, 1, generator=generator)], 1)
    return x


def make_outputs(base, data, names, sampler, args, device):
    full = (1 << len(names)) - 1
    generator = torch.Generator(device=device).manual_seed(12345 + args.seed_offset)
    full_model = fine_tune(base, [full], sampler, args.steps, generator, device)
    torch.save(full_model.state_dict(), Path(args.run) / "full.pt")  # for influence functions in analyse.py
    prompts, prompt_author = [], []
    for a, name in enumerate(names):
        held = data["held_out"][name].long()
        starts = torch.randint(len(held) - PROMPT, (args.per_author,), generator=torch.Generator().manual_seed(a))
        prompts.append(held[starts[:, None] + torch.arange(PROMPT)])
        prompt_author += [a] * args.per_author
    outputs = generate(full_model, torch.cat(prompts).to(device), generator, args.temperature)
    return {"outputs": outputs.cpu(), "prompt_author": prompt_author, "authors": names}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--authors", type=int, help="use only the first N authors")
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--steps", type=int, default=500, help="fine-tuning steps per coalition")
    p.add_argument("--base-steps", type=int, default=2000)
    p.add_argument("--base-seed", type=int, default=0,
                   help="seed for the base model; another value gives an independently trained base model")
    p.add_argument("--seed-offset", type=int, default=0,
                   help="added to each training run's seed, so a replication draws its own fine-tuning batches")
    p.add_argument("--at-once", type=int, default=32, help="coalitions trained together on the GPU")
    p.add_argument("--per-author", type=int, default=20, help="outputs prompted from each author's held-out text")
    p.add_argument("--temperature", type=float, default=1.0, help="sampling temperature for the outputs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    data = torch.load(args.data)
    names = data["authors"][: args.authors]
    n, device, run = len(names), args.device, Path(args.run)
    run.mkdir(parents=True, exist_ok=True)

    base = TinyGPT().to(device)
    if (run / "base.pt").exists():
        base.load_state_dict(torch.load(run / "base.pt", map_location=device))
    else:
        start = time.time()
        base = train_base(data["base"], args.base_steps, device, seed=args.base_seed)
        torch.save(base.state_dict(), run / "base.pt")
        print(f"base model: {time.time() - start:.0f} s")

    sampler = CoalitionSampler([data["train"][a] for a in names], device)
    if not (run / "outputs.pt").exists():
        torch.save(make_outputs(base, data, names, sampler, args, device), run / "outputs.pt")
    saved = torch.load(run / "outputs.pt")
    if saved["authors"] != names:
        raise SystemExit(f"{run} was made for other authors; use a new run folder")
    outputs = saved["outputs"].to(device)

    single = BatchedTinyGPT(1).to(device)
    copy_into_batch(single, 0, base)
    base_score = score(single, outputs)[0]
    windows, owner = held_out_windows(data, names, device)
    base_held = score_by_author(single, windows, owner, n)[0]

    utility, held = torch.zeros(0, 1 << n, len(outputs)), torch.zeros(0, 1 << n, n)
    if (run / "utility.pt").exists() and "held_out" in torch.load(run / "utility.pt"):
        saved = torch.load(run / "utility.pt")
        utility, held = saved["utility"], saved["held_out"]
    masks = list(range(1, 1 << n))
    for seed in range(len(utility), args.seeds):
        start, table, held_table = time.time(), torch.zeros(1 << n, len(outputs)), torch.zeros(1 << n, n)
        generator = torch.Generator(device=device).manual_seed(seed + args.seed_offset)
        for i in range(0, len(masks), args.at_once):
            chunk = masks[i:i + args.at_once]
            model = fine_tune(base, chunk, sampler, args.steps, generator, device)
            table[chunk] = (score(model, outputs) - base_score).cpu()
            held_table[chunk] = (score_by_author(model, windows, owner, n) - base_held).cpu()
            done = i // args.at_once + 1
            if done % 4 == 0:  # progress inside a seed, which is only saved when the seed ends
                print(f"  seed {seed}: {i + len(chunk)}/{len(masks)} coalitions, {time.time() - start:.0f} s", flush=True)
        utility, held = torch.cat([utility, table[None]]), torch.cat([held, held_table[None]])
        torch.save({"utility": utility, "held_out": held, "authors": names, "steps": args.steps}, run / "utility.pt")
        print(f"seed {seed}: {len(masks)} coalitions in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
