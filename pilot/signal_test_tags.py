"""Does generated text carry its prompt's author? A quick test that needs no full Shapley run (Dec 9, 2026).

    python signal_test.py DATA RUN --layers 6 --heads 6 --dim 192 --ctx 256 [--base base.pt] [--gen full.pt]

For one model size and context length it
  1. trains the base model as coalitions.train_base does (or loads --base), and reports its loss;
  2. fine-tunes, with coalitions.fine_tune, the model that writes the outputs (all authors, as make_outputs does),
     one model per single author, and --loo-runs sets of the all-author model plus the leave-one-out models;
  3. takes --per-author windows from each author's held-out text, cuts each into a prompt and the real text
     that follows, and lets the output model continue the prompt at temperatures 0.7 and 1.0, for several
     prompt lengths;
  4. scores every continuation (generated and real) under every model, and asks which author gets the most
     credit for it. Two kinds of credit, the two ends of the Shapley average:
       alone    gain of the one-author model over the base model (the author joins an empty coalition)
       last-in  the all-author model minus the leave-one-out model (the author joins last, as LOO does)
     "names" is how often the prompt's author gets the most credit (chance is 1 / authors); "share" is that
     author's mean share of the positive credit.
The real text after the prompt is the positive control: it is known to carry its author. A cyclic shift of
the author labels is the negative control: it must sit at or below chance.

--tag asks a different question: what if the prompt names the author? Every training window of every model then
starts with a six-character tag for its author ("<aus>" plus a newline), and so does every prompt, as in a
request "in the style of Austen". The prompt lengths count the tag, and one more kind of output has the tag as
its whole prompt. Without --tag nothing changes.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("data")
p.add_argument("run")
p.add_argument("--layers", type=int, required=True)
p.add_argument("--heads", type=int, required=True)
p.add_argument("--dim", type=int, required=True)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--base-steps", type=int, default=20000)
p.add_argument("--steps", type=int, default=500, help="fine-tuning steps per model")
p.add_argument("--base", help="an existing base.pt to reuse")
p.add_argument("--gen", help="an existing full.pt (the model that writes the outputs) to reuse")
p.add_argument("--per-author", type=int, default=40)
p.add_argument("--loo-runs", type=int, default=2)
p.add_argument("--at-once", type=int, default=12)
p.add_argument("--code", default=str(Path(__file__).resolve().parent.parent / "code"))
p.add_argument("--device", default=None)
p.add_argument("--tag", action="store_true", help="start every training window and every prompt with the author's tag")
p.add_argument("--smoke", action="store_true", help="tiny settings, to check that the script runs")
args = p.parse_args()
os.environ.update(CREDIT_LAYERS=str(args.layers), CREDIT_HEADS=str(args.heads), CREDIT_DIM=str(args.dim),
                  CREDIT_CTX=str(args.ctx))
sys.path.insert(0, args.code)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import coalitions as C  # noqa: E402
import model as M  # noqa: E402

assert (M.LAYERS, M.HEADS, M.DIM, M.CTX) == (args.layers, args.heads, args.dim, args.ctx), "model.py ignored the size"
device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
if args.smoke:
    args.base_steps, args.steps, args.per_author = 30, 5, 4
CTX, D, H = M.CTX, M.DIM, M.HEADS
TEMPS = (0.7, 1.0)


def sync():
    if device == "mps":
        torch.mps.synchronize()


def log(*a):
    print(*a, flush=True)


def train_base_logged(text, steps, seed=0, lr=1e-3):
    """coalitions.train_base, line for line, plus a loss printout every 2,000 steps."""
    torch.manual_seed(seed)
    net = M.TinyGPT().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    data = text.to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    running, t0 = [], time.time()
    for step in range(steps):
        if device == "mps" and step % 100 == 0:
            torch.mps.synchronize()
        starts = torch.randint(len(data) - CTX - 1, (M.BATCH,), generator=generator, device=device)
        batch = data[starts[:, None] + torch.arange(CTX + 1, device=device)].long()
        loss = F.cross_entropy(net(batch[:, :-1]).reshape(-1, M.VOCAB), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            running.append(float(loss.detach()))
        if (step + 1) % 2000 == 0 or step + 1 == steps:
            log(f"  base step {step + 1}: train loss {sum(running[-20:]) / len(running[-20:]):.3f} nats/char, "
                f"{(time.time() - t0) / (step + 1) * 1000:.0f} ms/step")
    return net


def as_batched(single):
    b = M.BatchedTinyGPT(1).to(device)
    M.copy_into_batch(b, 0, single)
    return b


@torch.no_grad()
def char_logp(net, seqs, first, at_once=64):
    """Log-probability of each character from position `first` on, given all before it, under each of the
    models stacked in `net`: (models, sequences, length - first). `first` >= 1."""
    n, parts = net.head.shape[0], []
    for i in range(0, len(seqs), at_once):
        x = seqs[i:i + at_once].long().to(device)[None].expand(n, -1, -1)
        logp = F.log_softmax(net(x[..., :-1]), -1).gather(-1, x[..., 1:, None]).squeeze(-1)
        parts.append(logp[..., first - 1:].float().cpu())
        sync()
    return torch.cat(parts, 1)


def score_all(groups, seqs, first):
    """char_logp under every model of every chunk in `groups`, concatenated over models."""
    return torch.cat([char_logp(net, seqs, first) for net in groups], 0)


@torch.no_grad()
def step_logits(G, tok, t, cache):
    """Logits for position t + 1 from the one-model BatchedTinyGPT G, given token `tok` at position t and the
    cached keys and values of the positions before it."""
    B = tok.shape[0]
    x = G.tok[0][tok] + G.pos[0][t]
    for layer, q_ in enumerate(G.layers):
        h = F.layer_norm(x, (D,)) * q_["ln1_w"][0] + q_["ln1_b"][0]
        q, k, v = (h @ q_["qkv_w"][0] + q_["qkv_b"][0]).split(D, dim=-1)
        q, k, v = (z.reshape(B, H, 1, D // H) for z in (q, k, v))
        if cache[layer] is None:
            cache[layer] = (k, v)
        else:
            cache[layer] = (torch.cat([cache[layer][0], k], 2), torch.cat([cache[layer][1], v], 2))
        keys, vals = cache[layer]
        att = (q @ keys.transpose(-1, -2)) / math.sqrt(D // H)
        y = (att.softmax(-1) @ vals).reshape(B, D)
        x = x + y @ q_["proj_w"][0] + q_["proj_b"][0]
        h = F.gelu((F.layer_norm(x, (D,)) * q_["ln2_w"][0] + q_["ln2_b"][0]) @ q_["fc_w"][0] + q_["fc_b"][0])
        x = x + h @ q_["out_w"][0] + q_["out_b"][0]
    return (F.layer_norm(x, (D,)) * G.lnf_w[0] + G.lnf_b[0]) @ G.head[0]


@torch.no_grad()
def generate(G, prompts, n_new, temperature, generator):
    """Continue each prompt by n_new sampled characters (the same sampling as coalitions.generate, with caching)."""
    x = prompts.long().to(device)
    cache = [None] * len(G.layers)
    for t in range(x.shape[1]):
        logits = step_logits(G, x[:, t], t, cache)
    new = []
    for j in range(n_new):
        nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)[:, 0]
        new.append(nxt)
        if j < n_new - 1:
            logits = step_logits(G, nxt, x.shape[1] + j, cache)
        if j % 16 == 0:
            sync()
    return torch.cat([x, torch.stack(new, 1)], 1).cpu()


@torch.no_grad()
def check_cache(G, windows):
    """The cached step must give the same logits as the plain forward pass; returns the largest difference."""
    x = windows[:4, :48].long().to(device)
    plain = G(x[None])[0]
    cache, worst = [None] * len(G.layers), 0.0
    for t in range(x.shape[1]):
        worst = max(worst, float((step_logits(G, x[:, t], t, cache) - plain[:, t]).abs().max()))
    return worst


def naming(credit, owner):
    """(how often the owner has the most credit, the owner's mean share of positive credit, the owner's mean rank).
    credit: (authors, outputs)."""
    cols = torch.arange(credit.shape[1])
    is_max = credit == credit.max(0, keepdim=True).values
    top = (is_max[owner, cols] / is_max.sum(0)).double().mean()
    pos = credit.clamp(min=0)
    total = pos.sum(0)
    share = (pos[owner, cols] / total.clamp(min=1e-30))[total > 0]
    rank = (credit > credit[owner, cols][None]).sum(0).double().mean() + 1
    return float(top), float(share.mean()) if len(share) else float("nan"), float(rank)


class TaggedSampler(C.CoalitionSampler):
    """coalitions.CoalitionSampler, with each window's first characters replaced by its author's tag."""

    def __init__(self, texts, device, tags):
        super().__init__(texts, device)
        self.tags = tags.to(device)

    def __call__(self, masks, generator):
        bits = torch.arange(len(self.room), device=self.device)
        members = (torch.tensor(masks, device=self.device)[:, None] >> bits & 1).float()
        authors = torch.multinomial(members * self.room, M.BATCH, replacement=True, generator=generator)
        offsets = (torch.rand(authors.shape, generator=generator, device=self.device) * self.room[authors]).long()
        starts = self.starts[authors] + offsets
        length = CTX + 1 - self.tags.shape[1]
        text = self.text[starts[..., None] + torch.arange(length, device=self.device)].long()
        return torch.cat([self.tags[authors], text], -1)  # (models, BATCH, CTX + 1), as the parent returns


def main():
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.data)
    names = data["authors"]
    n = len(names)
    full = (1 << n) - 1
    alphabet = data["alphabet"]
    params = sum(q.numel() for q in M.TinyGPT().parameters())
    log(f"CONFIG layers={M.LAYERS} heads={H} dim={D} ctx={CTX} params={params / 1e6:.2f}M device={device} "
        f"torch={torch.__version__} authors={n} fine-tune steps={args.steps} per-author={args.per_author}"
        + (" author tags=on" if args.tag else ""))
    tags = None
    if args.tag:
        if args.gen:
            raise SystemExit("--gen is a model trained without tags; leave it out with --tag")
        codes = ["<" + name[:3] + ">\n" for name in names]
        if len(set(codes)) != n:
            raise SystemExit("two authors share a tag")
        tags = torch.tensor([[alphabet.index(ch) for ch in code] for code in codes])
        log("tags: " + " ".join(repr(code) for code in codes))
    L = tags.shape[1] if args.tag else 0

    # 1. base model
    base = M.TinyGPT().to(device)
    if args.base or (run / "base.pt").exists():
        src = args.base or run / "base.pt"
        base.load_state_dict(torch.load(src, map_location=device))
        log(f"base model: loaded {src}")
    else:
        t0 = time.time()
        base = train_base_logged(data["base"], args.base_steps)
        torch.save(base.state_dict(), run / "base.pt")
        log(f"base model: {args.base_steps} steps in {time.time() - t0:.0f} s")
    base_b = as_batched(base)

    # held-out windows: each is CTX characters of one author's held-out text
    windows, owner = [], []
    for a, name in enumerate(names):
        held = data["held_out"][name].long()
        starts = torch.randint(len(held) - CTX, (args.per_author,), generator=torch.Generator().manual_seed(2000 + a))
        windows.append(held[starts[:, None] + torch.arange(CTX)])
        owner += [a] * args.per_author
    windows, owner = torch.cat(windows), torch.tensor(owner)
    g = torch.Generator().manual_seed(7)
    base_text = data["base"]
    bs = torch.randint(len(base_text) - CTX, (256,), generator=g)
    base_windows = base_text[bs[:, None] + torch.arange(CTX)].long()
    loss_base_own = -float(char_logp(base_b, base_windows, 1).mean())
    loss_base_auth = -float(char_logp(base_b, windows, 1).mean())
    log(f"base model loss (nats/char): {loss_base_own:.3f} on its own training books, "
        f"{loss_base_auth:.3f} on the authors' held-out text")

    # 2. fine-tuned models
    texts = [data["train"][a] for a in names]
    sampler = TaggedSampler(texts, device, tags) if args.tag else C.CoalitionSampler(texts, device)
    t0 = time.time()
    if args.gen:
        G = M.BatchedTinyGPT(1).to(device)
        G.load_state_dict(torch.load(args.gen, map_location=device))
        log(f"output model: loaded {args.gen}")
    else:
        G = C.fine_tune(base, [full], sampler, args.steps, torch.Generator(device=device).manual_seed(12345), device)
        log(f"output model: fine-tuned in {time.time() - t0:.0f} s")
    for q in G.parameters():
        q.requires_grad_(False)
    worst = check_cache(G, windows)
    log(f"cached sampling matches the plain forward pass to within {worst:.2e}")
    if not worst < 2e-3:
        raise SystemExit("cached sampling disagrees with the model; stopping")

    def tune(masks, seed):
        chunks, t0 = [], time.time()
        gen = torch.Generator(device=device).manual_seed(seed)
        for i in range(0, len(masks), args.at_once):
            net = C.fine_tune(base, masks[i:i + args.at_once], sampler, args.steps, gen, device)
            for q in net.parameters():
                q.requires_grad_(False)
            chunks.append(net)
            sync()
        per = (time.time() - t0) / len(masks)
        log(f"  fine-tuned {len(masks)} models, {args.at_once} at once: {per:.1f} s per model")
        return chunks, per

    singles, per_model = tune([1 << i for i in range(n)], 0)
    loo_sets = [tune([full] + [full ^ (1 << i) for i in range(n)], 100 + r)[0] for r in range(args.loo_runs)]
    loss_G = -float(char_logp(G, windows, 1).mean())
    log(f"output model loss on the authors' held-out text: {loss_G:.3f} nats/char (base {loss_base_auth:.3f})")

    # 3. prompts, real continuations and generated continuations
    half = CTX // 2
    plans = [(P, half, half) for P in (32, 64, 128) if P <= half]           # (prompt length, cut point, continuation)
    if CTX >= 128:
        plans.append((CTX * 3 // 4, CTX * 3 // 4, CTX // 4))
    if args.tag:
        plans.insert(0, (L, 0, half))  # the tag is the whole prompt

    def tagged(text):
        return torch.cat([tags[owner], text], 1) if args.tag else text
    gen_rng = torch.Generator(device=device).manual_seed(4242)
    results, samples = [], []
    for P, cut, cmax in plans:
        prompts = tagged(windows[:, cut - (P - L):cut])  # P characters, the tag included
        sources = {"real text": tagged(windows[:, cut - (P - L):cut + cmax])}
        for temp in TEMPS:
            sources[f"generated, T={temp}"] = generate(G, prompts, cmax, temp, gen_rng)
        for source, seqs in sources.items():
            assert seqs.shape[1] == P + cmax and bool((seqs[:, :P] == prompts).all())
            lp_base = score_all([base_b], seqs, P)[0]                       # (outputs, cmax)
            lp_single = score_all(singles, seqs, P)                         # (authors, outputs, cmax)
            lp_loo = [score_all(chunks, seqs, P) for chunks in loo_sets]    # each (1 + authors, outputs, cmax)
            alone_lp = score_all(singles, seqs[:, P:], 1) - score_all([base_b], seqs[:, P:], 1)  # prompt hidden
            for c in [c for c in (32, 64, 128) if c <= cmax]:
                alone = (lp_single[..., :c] - lp_base[None, :, :c]).mean(-1)
                last = [(lp[:1, :, :c] - lp[1:, :, :c]).mean(-1) for lp in lp_loo]
                last_avg = torch.stack(last).mean(0)
                row = {"prompt": P, "continuation": c, "source": source,
                       "alone": naming(alone, owner), "last_in": naming(last_avg, owner),
                       "last_in_one_run": naming(last[0], owner),
                       "alone_shuffled": naming(alone, owner.roll(args.per_author))[0],
                       "per_author_alone": [naming(alone[:, owner == a], owner[owner == a])[0] for a in range(n)],
                       "own_gain": float(alone[owner, torch.arange(len(owner))].mean()),
                       "other_gain": float((alone.sum(0) - alone[owner, torch.arange(len(owner))]).mean() / (n - 1))}
                if c == cmax:
                    row["alone_prompt_hidden"] = naming(alone_lp.mean(-1), owner)
                if len(last) > 1:
                    a_, b_ = last[0].flatten().double(), last[1].flatten().double()
                    row["last_in_run_corr"] = float(torch.corrcoef(torch.stack([a_, b_]))[0, 1])
                results.append(row)
            if source != "real text" and P in (L, 32, half):
                for a in range(0, n, max(1, n // 4)):
                    i = a * args.per_author
                    text = "".join(alphabet[int(ch)] for ch in seqs[i])
                    samples.append(f"[{names[a]}, prompt {P}, {source}] {text[:P]!r} >>> {text[P:]!r}")
        log(f"  scored prompt length {P}")

    # 4. report
    chance = 1 / n
    log(f"\nRESULT layers={M.LAYERS} dim={D} ctx={CTX} params={params / 1e6:.2f}M steps={args.steps}: "
        f"how often the prompt's author gets the most credit (chance {chance:.3f}); share = their share of credit")
    log(f"{'prompt':>6} {'cont.':>5}  {'source':<18} {'alone: names':>12} {'share':>6} {'rank':>5}   "
        f"{'last-in: names':>14} {'share':>6}  {'1 run':>6}  {'shifted labels':>14}")
    for r in results:
        log(f"{r['prompt']:>6} {r['continuation']:>5}  {r['source']:<18} {r['alone'][0]:>12.3f} {r['alone'][1]:>6.3f} "
            f"{r['alone'][2]:>5.2f}   {r['last_in'][0]:>14.3f} {r['last_in'][1]:>6.3f}  {r['last_in_one_run'][0]:>6.3f}  "
            f"{r['alone_shuffled']:>14.3f}")
    log("\nWith the prompt hidden from the scoring models (the continuation alone), alone-credit names the author:")
    for r in results:
        if "alone_prompt_hidden" in r:
            log(f"  prompt {r['prompt']:>3}, continuation {r['continuation']:>3}, {r['source']:<18} "
                f"{r['alone_prompt_hidden'][0]:.3f}")
    main_rows = [r for r in results if r["prompt"] == half and r["continuation"] == half]
    log("\nPer author (prompt and continuation of half the context), alone-credit naming rate:")
    log("  " + " ".join(f"{name[:9]:>9}" for name in names))
    for r in main_rows:
        log("  " + " ".join(f"{v:>9.2f}" for v in r["per_author_alone"]) + f"   {r['source']}")
    log("\nSamples (prompt >>> continuation):")
    for s in samples:
        log("  " + s)
    out = {"config": {"layers": M.LAYERS, "heads": H, "dim": D, "ctx": CTX, "params": params, "steps": args.steps,
                      "base_steps": args.base_steps, "per_author": args.per_author, "loo_runs": args.loo_runs,
                      "authors": names, "device": device, "tag": args.tag},
           "loss": {"base_on_base_books": loss_base_own, "base_on_authors": loss_base_auth, "output_model_on_authors": loss_G},
           "seconds_per_fine_tune": per_model, "chance": chance, "rows": results, "samples": samples}
    (run / "signal.json").write_text(json.dumps(out, indent=1))
    log(f"\nwrote {run / 'signal.json'}; {per_model:.1f} s per fine-tune")


if __name__ == "__main__":
    main()
