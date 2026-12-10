"""Does the all-author model learn to use an author tag? (Dec 9, 2026)

Fine-tunes the all-author model with a six-character author tag at the start of every training window, then
scores each held-out window after its own author's tag and after each other author's tag. If the model uses
the tag, the text is more likely after the right tag. Needs one fine-tuned model per number of steps.

    CREDIT_LAYERS=4 CREDIT_HEADS=4 CREDIT_DIM=128 CREDIT_CTX=64 python tag_use.py DATA BASE.pt STEPS[,STEPS...]
"""
import sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rerun" / "laptop-code"))  # the Mac's model.py and coalitions.py
import coalitions as C
import model as M

data, base_file, steps_list = torch.load(sys.argv[1]), sys.argv[2], [int(s) for s in sys.argv[3].split(",")]
device = sys.argv[4] if len(sys.argv) > 4 else "cpu"
names, alphabet, CTX = data["authors"], data["alphabet"], M.CTX
n = len(names)
tags = torch.tensor([[alphabet.index(ch) for ch in "<" + name[:3] + ">\n"] for name in names])
L = tags.shape[1]


class TaggedSampler(C.CoalitionSampler):
    def __call__(self, masks, generator):
        bits = torch.arange(len(self.room), device=self.device)
        members = (torch.tensor(masks, device=self.device)[:, None] >> bits & 1).float()
        authors = torch.multinomial(members * self.room, M.BATCH, replacement=True, generator=generator)
        offsets = (torch.rand(authors.shape, generator=generator, device=self.device) * self.room[authors]).long()
        starts = self.starts[authors] + offsets
        text = self.text[starts[..., None] + torch.arange(CTX + 1 - L, device=self.device)].long()
        return torch.cat([tags.to(self.device)[authors], text], -1)


base = M.TinyGPT().to(device)
base.load_state_dict(torch.load(base_file, map_location=device))
sampler = TaggedSampler([data["train"][a] for a in names], device)
windows, owner = [], []
for a, name in enumerate(names):
    held = data["held_out"][name].long()
    starts = torch.randint(len(held) - CTX, (40,), generator=torch.Generator().manual_seed(2000 + a))
    windows.append(held[starts[:, None] + torch.arange(CTX - L)])
    owner += [a] * 40
windows, owner = torch.cat(windows), torch.tensor(owner)


@torch.no_grad()
def text_logp(net, tag):  # mean log-likelihood per text character of every window after the given tag(s)
    x = torch.cat([tag, windows], 1).to(device)[None]
    out = []
    for i in range(0, x.shape[1], 64):
        part = x[:, i:i + 64]
        logp = F.log_softmax(net(part[..., :-1]), -1).gather(-1, part[..., 1:, None]).squeeze(-1)
        out.append(logp[0, :, L - 1:].mean(-1).cpu())
    return torch.cat(out)


print(f"model {M.LAYERS} layers, {M.DIM} dims, context {CTX}; {len(windows)} held-out windows of {CTX - L} characters; chance {1 / n:.3f}")
for steps in steps_list:
    t0 = time.time()
    G = C.fine_tune(base, [(1 << n) - 1], sampler, steps, torch.Generator(device=device).manual_seed(12345), device)
    by_tag = torch.stack([text_logp(G, tags[b][None].expand(len(windows), -1)) for b in range(n)])  # (tags, windows)
    right = by_tag[owner, torch.arange(len(owner))]
    wrong = (by_tag.sum(0) - right) / (n - 1)
    gain = right - wrong
    best = (by_tag.argmax(0) == owner).double().mean()
    se = gain.std() / len(gain) ** 0.5
    per_author = " ".join(f"{names[a][:4]} {gain[owner == a].mean():+.3f}" for a in range(n))
    print(f"{steps:>5} fine-tune steps ({time.time() - t0:.0f} s): right tag minus wrong tags {gain.mean():+.4f} nats/char "
          f"(standard error {se:.4f}); the right tag is the best of {n} for {best:.3f} of windows; loss after the right tag {-right.mean():.3f}", flush=True)
    print("      by author: " + per_author, flush=True)
