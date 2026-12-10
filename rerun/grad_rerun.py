"""The methods that need no retraining, for a rerun.py run folder, on held-out text (Dec 9, 2026).

    python grad_rerun.py data11.pt runs/NAME [--threads 6] [--models 8] [--if-models 4] [--only similarity,logra]
    python grad_rerun.py data11.pt runs/NAME --print     # the table from what is saved; computes and writes nothing

On the same held-out windows as rerun.py (32 per author) it computes each author's credit under
  text similarity      TF-IDF of character trigrams, no model (similarity.py)
  LoGra                16 x 16 PCA projections per layer, empirical Fisher (logra.py)
  TRAK                 margin gradients projected to 1,024 random dimensions (the Nov 5 trak.py)
  influence functions  Gauss-Newton curvature, conjugate gradient, damping 0.01 (as influence.py, see below)
first on the run's all-author model full.pt, with training windows sampled as heldout.py and trak.py sample them.
With --models M it then fine-tunes M more all-author models from base.pt on the CPU, each with its own batches
(as trak.py does for its ensemble), and repeats LoGra and TRAK on each and influence functions on the first
--if-models of them. That gives "TRAK, M models" and each method's spread over all-author models.

Then it grades them like summary.py: credit summed over texts, negative totals paid 0, misallocated fraction
against exact Shapley on all finished seeds of utility.pt. It also prints how far each method's shares are from
averaged leave-one-out's and from pay-by-volume's, how often it names a text's own author, the shares and the
credit tables. Everything is saved as soon as it is computed (influence functions after each author), so the
same command carries on after a stop. Files in the run folder:
  methods_held.pt        {method: (authors, text authors)}, on full.pt; also "TRAK, M models"
  methods_grad_runs.pt   {method: {model: (authors, text authors)}}, on the M more models
  grad_models.pt, trak_parts.pt, influence_part_*.pt   the more models, their TRAK features, the solved vectors
  grad_log.txt, grad_summary.json                      progress, and the table's numbers in full

Influence functions here are influence.author_influence with two changes that do not change the numbers
(test_grad_rerun.py checks this against influence.py): the Gauss-Newton product is summed over chunks of
--at-once training windows, rebuilt for every product, so memory is set by the chunk and not by the sample;
and the outputs' gradients are used one at a time instead of being stacked. TRAK is trak.author_trak cut in two,
features per model and then scores, so that one model's features serve the ensemble and that model alone.
Everything runs on the CPU: LoGra and TRAK need float64, which Apple's GPU does not have.
"""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import coalitions as C
from credit import mean_ci, misallocated, pay_by_volume, shapley, shares, total_credit
from model import CTX, VOCAB, BatchedTinyGPT, TinyGPT

SIMILARITY, LOGRA, TRAK1, INFLUENCE = "text similarity", "LoGra", "TRAK, 1 model", "influence functions"


def flat(grads):
    return torch.cat([g.reshape(-1) for g in grads])


def conjugate_gradient(apply, v, iters=100, rtol=1e-6):
    """influence.conjugate_gradient, also returning the number of products used."""
    x = torch.zeros_like(v)
    r = v.clone()
    p = r.clone()
    rs = r @ r
    used = 0
    for _ in range(iters):
        ap = apply(p)
        used += 1
        curvature = p @ ap
        if curvature <= 0:
            break
        alpha = rs / curvature
        x += alpha * p
        r -= alpha * ap
        rs_new = r @ r
        if rs_new.sqrt() <= rtol * v.norm():
            rs = rs_new
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x, float(rs.sqrt() / v.norm().clamp(min=1e-300)), used


def ggn_product(model, params, windows, window_weight, x, damping, at_once):
    """(J^T S J + damping) x, summed over chunks of windows. J is the Jacobian of the logits, S the softmax
    cross-entropy's Hessian in the logits times each window's weight per token (window_weight)."""
    tokens = windows.shape[1] - 1
    out = damping * x
    for lo in range(0, len(windows), at_once):
        chunk = windows[lo:lo + at_once]
        logits = model(chunk[None, :, :-1])[0].reshape(-1, VOCAB)
        probs = torch.softmax(logits, -1).detach()
        dummy = torch.zeros_like(logits, requires_grad=True)
        jt_dummy = flat(torch.autograd.grad(logits, params, dummy, create_graph=True))
        jx = torch.autograd.grad(jt_dummy, dummy, x, retain_graph=True)[0].detach()
        weight = window_weight[lo:lo + at_once].repeat_interleave(tokens)[:, None]
        sjx = (probs * jx - probs * (probs * jx).sum(-1, keepdim=True)) * weight
        out = out + flat(torch.autograd.grad(logits, params, sjx)).detach()
    return out


def influence_held(model, author_windows, outputs, prompt=1, damping=0.01, iters=100, at_once=16,
                   saved=None, on_author=None):
    """Predicted leave-one-out credit (authors, outputs), as influence.author_influence(curvature="ggn").

    saved:     {author index: solved vector} from an earlier, interrupted call
    on_author: called as on_author(i, solved_i, relative_residual, products) after each author's solve;
               if it returns True the call stops there and returns None
    """
    params = [p for p in model.parameters() if p.requires_grad]
    sizes = torch.tensor([len(w) for w in author_windows], dtype=torch.float64)
    weights = (sizes / sizes.sum()).tolist()
    windows = torch.cat([w.long() for w in author_windows])
    tokens = windows.shape[1] - 1
    dtype = params[0].dtype
    # each token of author i's windows weighs w_i / (its windows x tokens), so the product matches the training loss
    window_weight = torch.cat([torch.full((len(w),), wt / (len(w) * tokens), dtype=dtype)
                               for w, wt in zip(author_windows, weights)])

    def nll_sum(x, start=0):  # summed, not averaged, so that chunks add up
        logits = model(x[None, :, :-1])[0]
        losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
        return losses.view(len(x), -1)[:, start:].sum()

    def mean_loss_grad(w):  # gradient of an author's mean training loss
        total = torch.zeros(sum(p.numel() for p in params), dtype=dtype)
        for lo in range(0, len(w), at_once):
            total += flat(torch.autograd.grad(nll_sum(w[lo:lo + at_once].long()), params)).detach()
        return total / (len(w) * tokens)

    def apply(x):
        return ggn_product(model, params, windows, window_weight, x, damping, at_once)

    saved = dict(saved or {})
    with sdpa_kernel(SDPBackend.MATH):  # the second derivative of attention needs the plain kernel
        for i, w in enumerate(author_windows):
            if i not in saved:
                solved, residual, used = conjugate_gradient(apply, mean_loss_grad(w), iters)
                saved[i] = solved
                if on_author and on_author(i, solved, residual, used):
                    return None
        solved = torch.stack([saved[i] for i in range(len(author_windows))])
        credit = torch.zeros(len(author_windows), len(outputs), dtype=dtype)
        for o, output in enumerate(outputs):
            length = output.shape[0] - 1 - (prompt - 1)
            g = flat(torch.autograd.grad(nll_sum(output.long()[None], prompt - 1), params)).detach() / length
            credit[:, o] = solved @ g
    return torch.as_tensor(weights, dtype=dtype)[:, None] * credit


def trak_part(trak, model, author_windows, texts, k, seed):
    """One model's share of trak.author_trak: its training features and Q, its text features and text scale."""
    f, q = trak.projected_features(model, torch.cat(author_windows).long(), k, seed)
    text_f, text_q = trak.projected_features(model, texts.long(), k, seed, 0)
    return {"f": f, "q": q, "text_f": text_f, "scale": text_q / (texts.shape[1] - 1)}


def trak_credit(trak, parts, author_windows):
    """The rest of trak.author_trak: (authors, texts) credit from one or several models' parts."""
    owner = torch.cat([torch.full((len(w),), i) for i, w in enumerate(author_windows)])
    tau = (trak.trak_scores([p["f"] for p in parts], [p["q"] for p in parts], [p["text_f"] for p in parts])
           * torch.stack([p["scale"] for p in parts]).double().mean(0)[:, None])
    return torch.stack([tau[:, owner == i].sum(1) for i in range(len(author_windows))])


def sample_windows(data, names, total, least, generator):
    """Training windows in proportion to each author's text, as heldout.py (256, at least 8) and trak.py
    (2,048, at least 32) draw them."""
    sizes = [len(data["train"][a]) for a in names]
    windows = []
    for a, size in zip(names, sizes):
        starts = torch.randint(size - CTX - 1, (max(least, round(total * size / sum(sizes))),), generator=generator)
        windows.append(data["train"][a].long()[starts[:, None] + torch.arange(CTX + 1)])
    return windows


def slot(batched, m):
    """Model slot m of a BatchedTinyGPT as a one-model BatchedTinyGPT (as trak.slot)."""
    one = BatchedTinyGPT(1)
    with torch.no_grad():
        for (_, p), (_, q) in zip(one.named_parameters(), batched.named_parameters()):
            p.copy_(q[m:m + 1])
    return one


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def save(obj, path):
    torch.save(obj, str(path) + ".tmp")
    Path(str(path) + ".tmp").replace(path)


def compute(args, run, data, state, held, owner, methods, by_model):
    names = state["authors"]
    n = len(names)

    def log(line):
        print(line, flush=True)
        with open(run / "grad_log.txt", "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")

    def per_author(credit):  # (authors, windows) -> (authors, text authors), as heldout.py
        return torch.stack([credit[:, owner == b].mean(1) for b in range(n)], 1).double()

    def keep(name, credit, start, model=None):
        if not bool(torch.isfinite(credit).all()):
            raise SystemExit(f"{name}: the credit is not finite, nothing saved")
        if model is None:
            methods[name] = credit
            save(methods, run / "methods_held.pt")
        else:
            by_model.setdefault(name, {})[model] = credit
            save(by_model, run / "methods_grad_runs.pt")
        log(f"done: {name}{'' if model is None else f', model {model}'} in {time.time() - start:.0f} s")

    only = args.only.split(",")
    unknown = set(only) - {"similarity", "logra", "trak", "influence"}
    if unknown:
        raise SystemExit(f"unknown method(s) {sorted(unknown)}")
    full = BatchedTinyGPT(1)
    full.load_state_dict(torch.load(run / "full.pt", map_location="cpu"))
    log(f"{run}: {n} authors, {len(held)} held-out windows of {CTX + 1}, {sum(q.numel() for q in full.parameters())} "
        f"parameters, {args.threads} threads, torch {torch.__version__}; md5 full.pt {md5(run / 'full.pt')}, "
        f"data {md5(args.data)}, this script {md5(__file__)}; already done: {list(methods) or 'nothing'}"
        + (f", on more models: { {k: sorted(v) for k, v in by_model.items()} }" if by_model else ""))
    small = sample_windows(data, names, args.windows, 8, torch.Generator().manual_seed(0))
    solves = [0]  # author solves in this call, for --stop-after

    def influence(model, label, start):
        """Influence functions on one model, resumed from its part file. None if asked to stop."""
        part = run / f"influence_part_{label}.pt"
        key = [md5(run / "full.pt"), [len(w) for w in small], args.iters, 0.01]
        saved = torch.load(part) if part.exists() else {"key": key, "solved": {}}
        if saved["key"] != key:
            raise SystemExit(f"{part} was made with other settings: {saved['key']}, not {key}")
        log(f"influence functions, {label}: {sum(len(w) for w in small)} training windows, {args.at_once} at once, "
            f"authors already solved: {sorted(saved['solved'])}")

        def on_author(i, solved, residual, used):
            saved["solved"][i] = solved
            save(saved, part)
            solves[0] += 1
            log(f"influence functions, {label}: {names[i]} solved, {used} products, relative residual "
                f"{residual:.1e}, {time.time() - start:.0f} s so far")
            return args.stop_after is not None and solves[0] >= args.stop_after

        return influence_held(model, small, held, 1, 0.01, args.iters, args.at_once, saved["solved"], on_author)

    trak = wide = None
    if "trak" in only:
        spec = importlib.util.spec_from_file_location("trak_file", args.trak_file)
        trak = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trak)
        log(f"TRAK code: {args.trak_file}, md5 {md5(args.trak_file)}")
        wide = sample_windows(data, names, args.trak_windows, 32, torch.Generator().manual_seed(0))

    # the run's own all-author model
    for name in only:
        start = time.time()
        if name == "similarity" and SIMILARITY not in methods:
            from similarity import similarity_credit
            keep(SIMILARITY, per_author(similarity_credit([data["train"][a] for a in names], held)), start)
        elif name == "logra" and LOGRA not in methods:
            from logra import author_logra
            keep(LOGRA, per_author(author_logra(full, small, held, 1)), start)
        elif name == "trak" and TRAK1 not in methods:
            keep(TRAK1, per_author(trak_credit(trak, [trak_part(trak, full, wide, held, args.k, 0)], wide)), start)
        elif name == "influence" and INFLUENCE not in methods:
            credit = influence(full, "full", start)
            if credit is None:
                return log("stopped early, as asked")
            keep(INFLUENCE, per_author(credit), start)

    # more all-author models: each fine-tuned from the base model with its own batches
    if not args.models or not set(only) & {"logra", "trak", "influence"}:
        return
    file = run / "grad_models.pt"
    if file.exists():
        more = torch.load(file)
        if (more["count"], more["steps"]) != (args.models, state["steps"]):
            raise SystemExit(f"{file} holds {more['count']} models of {more['steps']} steps, not {args.models} of "
                             f"{state['steps']}")
    else:
        start = time.time()
        base = TinyGPT()
        base.load_state_dict(torch.load(run / "base.pt", map_location="cpu"))
        sampler = C.CoalitionSampler([data["train"][a] for a in names], "cpu")
        generator = torch.Generator(device="cpu").manual_seed(777)  # trak.py's seed for its ensemble
        batch = C.fine_tune(base, [(1 << n) - 1] * args.models, sampler, state["steps"], generator, "cpu")
        more = {"count": args.models, "steps": state["steps"], "state": batch.state_dict()}
        save(more, file)
        log(f"done: {args.models} more all-author models, {state['steps']} steps each, in {time.time() - start:.0f} s")
    batch = BatchedTinyGPT(args.models)
    batch.load_state_dict(more["state"])
    models = [slot(batch, m) for m in range(args.models)]
    for name in only:
        if name == "logra":
            from logra import author_logra
            for m in range(args.models):
                if m not in by_model.get(LOGRA, {}):
                    start = time.time()
                    keep(LOGRA, per_author(author_logra(models[m], small, held, 1)), start, m)
        elif name == "trak":
            parts = torch.load(run / "trak_parts.pt") if (run / "trak_parts.pt").exists() else {}
            for m in range(args.models):
                if m not in parts:
                    start = time.time()
                    parts[m] = trak_part(trak, models[m], wide, held, args.k, 100 + m)  # trak.py: seed=100
                    save(parts, run / "trak_parts.pt")
                    log(f"done: TRAK features, model {m} in {time.time() - start:.0f} s")
                if m not in by_model.get(TRAK1, {}):
                    keep(TRAK1, per_author(trak_credit(trak, [parts[m]], wide)), time.time(), m)
            together = f"TRAK, {args.models} models"
            if together not in methods:
                keep(together, per_author(trak_credit(trak, [parts[m] for m in range(args.models)], wide)), time.time())
        elif name == "influence":
            for m in range(min(args.if_models, args.models)):
                if m not in by_model.get(INFLUENCE, {}):
                    start = time.time()
                    credit = influence(models[m], f"m{m}", start)
                    if credit is None:
                        return log("stopped early, as asked")
                    keep(INFLUENCE, per_author(credit), start, m)


def table(args, run, data, state, owner, methods, by_model):
    """The numbers, graded as summary.py grades, as a dict; and printed."""
    names = state["authors"]
    n = len(names)
    finished = [s for s, done in enumerate(state["done"]) if done == (1 << n) - 1]
    if not finished:
        raise SystemExit(f"no finished seed yet: {state['done']}")
    truth = total_credit(shapley(state["held_out"][finished].double().mean(0)))  # exact Shapley, per author
    volume = pay_by_volume([len(data["train"][a]) for a in names])
    loo, loo_runs = None, 0
    if (run / "loo_runs.pt").exists():
        runs = torch.load(run / "loo_runs.pt")["held_windows"].double()  # (runs, 1 + n, windows)
        by_author = torch.stack([runs[..., owner == a].mean(-1) for a in range(n)], -1)
        loo, loo_runs = total_credit((by_author[:, :1] - by_author[:, 1:]).mean(0)), len(runs)

    def grade(credit):
        total = total_credit(credit)
        return {"misallocated": float(misallocated(total, truth)),
                "from_loo": float(misallocated(total, loo)) if loo is not None else None,
                "from_volume": float(misallocated(total, volume)),
                "names_author": int((credit.argmax(0) == torch.arange(n)).sum()),
                "shares": shares(total).tolist(), "credit_by_text_author": credit.tolist()}

    r = {"authors": names, "seeds": finished, "loo_runs": loo_runs,
         "equal_split": float(misallocated(torch.ones(n, dtype=torch.float64), truth)),
         "pay_by_volume": float(misallocated(volume, truth)),
         "loo_all_runs": float(misallocated(loo, truth)) if loo is not None else None,
         "shapley_shares": shares(truth).tolist(), "volume_shares": shares(volume).tolist(),
         "loo_shares": shares(loo).tolist() if loo is not None else None,
         "methods": {name: grade(credit) for name, credit in methods.items()}, "more_models": {}}
    for name, per in by_model.items():
        errors = torch.tensor([float(misallocated(total_credit(per[m]), truth)) for m in sorted(per)], dtype=torch.float64)
        mean, half = mean_ci(errors)
        r["more_models"][name] = {"models": sorted(per), "misallocated": errors.tolist(), "mean": float(mean),
                                  "half_width_95": float(half)}

    line = lambda values: "  ".join(f"{a} {s:.3f}" for a, s in zip(names, values))  # noqa: E731
    print(f"\n=== held-out text, methods without retraining; truth: exact Shapley on finished seed(s) {finished}")
    print(f"misallocated revenue (then: distance of the shares from averaged leave-one-out's over {loo_runs} fresh "
          f"runs, from pay-by-volume's; texts whose own author is credited most)")
    print(f"  {'equal split':<22} {r['equal_split']:.3f}")
    print(f"  {'pay-by-volume':<22} {r['pay_by_volume']:.3f}")
    if loo is not None:
        print(f"  {'leave-one-out, ' + str(loo_runs) + ' runs':<22} {r['loo_all_runs']:.3f}")
    for name, m in r["methods"].items():
        from_loo = f"{m['from_loo']:.3f}" if m["from_loo"] is not None else "  -  "
        print(f"  {name:<22} {m['misallocated']:.3f}   (leave-one-out {from_loo}, volume {m['from_volume']:.3f}; "
              f"own author top for {m['names_author']} of {n})")
    if r["more_models"]:
        print("misallocated revenue on more all-author models, each fine-tuned with its own batches "
              "(mean, 95% t-interval, then each model)")
        for name, m in r["more_models"].items():
            print(f"  {name:<22} {m['mean']:.3f} +/- {m['half_width_95']:.3f}   ({len(m['models'])} models: "
                  + ", ".join(f"{e:.3f}" for e in m["misallocated"]) + ")")
    print(f"shares\n  {'exact Shapley':<22} " + line(r["shapley_shares"]))
    if loo is not None:
        print(f"  {'leave-one-out':<22} " + line(r["loo_shares"]))
    print(f"  {'pay-by-volume':<22} " + line(r["volume_shares"]))
    for name, m in r["methods"].items():
        print(f"  {name:<22} " + line(m["shares"]))
    print("credit; rows: the author credited, columns: the author the text came from; each table scaled so that its "
          "largest entry is 1000")
    for name, m in r["methods"].items():
        credit = torch.tensor(m["credit_by_text_author"], dtype=torch.float64)
        scale = 1000 / float(credit.abs().max().clamp(min=1e-300))
        print(f"  {name}")
        print("  " + " " * 12 + "".join(f"{a[:9]:>10}" for a in names))
        for a, row in zip(names, credit):
            print(f"  {a:<12}" + "".join(f"{scale * float(v):>+10.1f}" for v in row))
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run")
    p.add_argument("--threads", type=int, default=6, help="CPU threads (leave some for the GPU queue)")
    p.add_argument("--at-once", type=int, default=16, help="training windows per chunk in influence functions")
    p.add_argument("--windows", type=int, default=256, help="training windows for influence functions and LoGra")
    p.add_argument("--trak-windows", type=int, default=2048)
    p.add_argument("--k", type=int, default=1024, help="TRAK's projection dimension")
    p.add_argument("--iters", type=int, default=100, help="conjugate-gradient products per author, at most")
    p.add_argument("--only", default="similarity,logra,trak,influence", help="methods to compute, in this order")
    p.add_argument("--models", type=int, default=0, help="more all-author models to fine-tune and repeat the methods on")
    p.add_argument("--if-models", type=int, default=4, help="how many of them get influence functions")
    p.add_argument("--trak-file", default="rerun/trak_original.py", help="the trak.py to use (the original TRAK file)")
    p.add_argument("--stop-after", type=int, help="stop after this many author solves of influence functions (restart test)")
    p.add_argument("--print", action="store_true", help="only print the table from what is saved")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    run = Path(args.run)
    data, state = torch.load(args.data), torch.load(run / "utility.pt")
    names = state["authors"]
    held, owner = C.held_out_windows(data, names, "cpu")
    if not torch.equal(owner, state["window_author"]):
        raise SystemExit("the held-out windows are not the ones utility.pt was scored on")
    methods = torch.load(run / "methods_held.pt") if (run / "methods_held.pt").exists() else {}
    by_model = torch.load(run / "methods_grad_runs.pt") if (run / "methods_grad_runs.pt").exists() else {}
    if not args.print:
        compute(args, run, data, state, held, owner, methods, by_model)
    result = table(args, run, data, state, owner, methods, by_model)
    if not args.print:
        (run / "grad_summary.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
