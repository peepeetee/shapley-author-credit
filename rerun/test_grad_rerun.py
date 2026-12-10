"""Checks grad_rerun.py's own pieces against the code they stand in for, on a small random model.

    CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=16 CREDIT_CTX=32 PYTHONPATH=code \
        python test_grad_rerun.py [grad_rerun.py] [trak.py]

1. ggn_product against the product written out with the full Jacobian of the logits and a dense S, for several
   chunk sizes (one of them leaves a last, smaller chunk).
2. influence_held against influence.author_influence (float64, 8 conjugate-gradient products, a sample whose
   token weights are exact in float32, with and without a prompt), for several chunk sizes. With more products
   the two drift apart by rounding alone, as two chunk sizes of the same code do: conjugate gradient on this
   badly conditioned system has not converged and magnifies the last digit. So the longer runs (float64 at 40
   products, float32 at 100) are only required to stay close, and the drift is printed.
3. A stopped influence_held picked up again from its saved vectors gives the uninterrupted answer, bit for bit.
4. trak_part + trak_credit against trak.author_trak: one model, an ensemble, and one model of the ensemble.
The first argument lets test_mutants.sh run the same checks on copies with a planted fault, which must fail
(with QUICK=1, which leaves out the two long runs of check 2).
"""
import importlib.util
import os
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from influence import author_influence
from model import CTX, VOCAB, BatchedTinyGPT


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G = load(sys.argv[1] if len(sys.argv) > 1 else "grad_rerun.py", "grad_rerun_under_test")
TRAK = load(sys.argv[2] if len(sys.argv) > 2 else "rerun/trak_original.py", "trak_file")
assert CTX == 32, "run with CREDIT_LAYERS=2 CREDIT_HEADS=2 CREDIT_DIM=16 CREDIT_CTX=32"


def model(seed, dtype=torch.float64):
    """A model whose attention and layer norms matter: the usual small random start plus a larger random shift."""
    torch.manual_seed(seed)
    m = BatchedTinyGPT(1).to(dtype)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.3 * torch.randn_like(p))
    return m


def test_product():
    m = model(1)
    params = list(m.parameters())
    torch.manual_seed(2)
    windows = torch.randint(0, VOCAB, (5, 9))                   # 5 windows of 8 scored characters
    weight = (torch.rand(5, dtype=torch.float64) + 0.5) / 40    # a different weight per window
    x = torch.randn(sum(p.numel() for p in params), dtype=torch.float64)
    with sdpa_kernel(SDPBackend.MATH):
        logits = m(windows[None, :, :-1])[0].reshape(-1, VOCAB)
        jac = torch.stack([torch.cat([g.reshape(-1) for g in torch.autograd.grad(v, params, retain_graph=True)])
                           for v in logits.reshape(-1)])        # (windows x 8 x VOCAB, parameters)
        probs = torch.softmax(logits.detach(), -1)
        s = torch.stack([torch.diag(p) - torch.outer(p, p) for p in probs]) * weight.repeat_interleave(8)[:, None, None]
        jx = (jac @ x).view(-1, VOCAB)
        want = jac.T @ torch.einsum("tij,tj->ti", s, jx).reshape(-1) + 0.01 * x
        for at_once in (1, 2, 5, 16):                            # 2 leaves a last chunk of one window
            got = G.ggn_product(m, params, windows, weight, x, 0.01, at_once)
            gap = float((got - want).abs().max() / want.abs().max())
            print(f"1. Gauss-Newton product, {at_once} at once: largest relative gap to the written-out product {gap:.1e}")
            assert gap < 1e-9, "the chunked product is not J^T S J x + damping x"


def sample(seed, counts=(3, 5, 8), outputs=6, length=29):
    torch.manual_seed(seed)
    return [torch.randint(0, VOCAB, (c, CTX + 1)) for c in counts], torch.randint(0, VOCAB, (outputs, length))


def test_reference():
    m = model(3)
    windows, outputs = sample(4)  # 16 windows x 32 characters: every token weighs 1/512, exact in float32 too
    def gap(a, b):
        return float((a - b).abs().max() / b.abs().max())

    for prompt in (1, 4):
        want = author_influence(m, windows, outputs, prompt=prompt, damping=0.01, iters=8, curvature="ggn")
        for at_once in (1, 3, 5, 16):
            got = G.influence_held(m, windows, outputs, prompt, 0.01, 8, at_once)
            print(f"2. influence functions, prompt {prompt}, 8 products, {at_once} at once: largest relative gap to "
                  f"influence.py {gap(got, want):.1e}")
            assert gap(got, want) < 1e-9, "influence_held is not influence.author_influence"
    for dtype, iters in () if os.environ.get("QUICK") else ((torch.float64, 40), (torch.float32, 100)):
        mm = model(3, dtype)
        want = author_influence(mm, windows, outputs, prompt=1, damping=0.01, iters=iters, curvature="ggn").double()
        got = {c: G.influence_held(mm, windows, outputs, 1, 0.01, iters, c).double() for c in (5, 16)}
        corr = float(torch.corrcoef(torch.stack([got[5].flatten(), want.flatten()]))[0, 1])
        print(f"2. influence functions, {str(dtype)[6:]}, {iters} products: largest relative gap to influence.py "
              f"{gap(got[5], want):.1e} (5 at once) and {gap(got[16], want):.1e} (16 at once), between the two chunk "
              f"sizes {gap(got[5], got[16]):.1e}; correlation with influence.py {corr:.6f}")
        assert max(gap(got[5], want), gap(got[16], want)) < 0.05 and corr > 0.999, "the long run is far from influence.py"


def test_resume():
    m = model(5)
    windows, outputs = sample(6, (4, 3, 6, 3))
    kept, first_call, second_call = {}, [], []

    def stop_after_two(i, solved, residual, used):
        kept[i] = solved.clone()
        first_call.append(i)
        return len(first_call) >= 2

    assert G.influence_held(m, windows, outputs, 1, 0.01, 15, 4, None, stop_after_two) is None
    resumed = G.influence_held(m, windows, outputs, 1, 0.01, 15, 4, kept, lambda i, *rest: second_call.append(i))
    whole = G.influence_held(m, windows, outputs, 1, 0.01, 15, 4)
    print(f"3. stopped after authors {first_call}, picked up with {second_call}: "
          f"largest difference from one go {float((resumed - whole).abs().max()):.1e}")
    assert first_call == [0, 1] and second_call == [2, 3] and torch.equal(resumed, whole), "the restart changes the answer"


def test_trak():
    models = [model(10 + i, torch.float32) for i in range(3)]
    windows, texts = sample(7, (4, 6, 5), 7, CTX + 1)
    one = G.trak_credit(TRAK, [G.trak_part(TRAK, models[0], windows, texts, 64, 0)], windows)
    assert torch.equal(one, TRAK.author_trak([models[0]], windows, texts, 64)), "one model: not trak.author_trak"
    parts = [G.trak_part(TRAK, mm, windows, texts, 64, 100 + i) for i, mm in enumerate(models)]
    together = G.trak_credit(TRAK, parts, windows)
    assert torch.equal(together, TRAK.author_trak(models, windows, texts, 64, seed=100)), "ensemble: not trak.author_trak"
    for i, mm in enumerate(models):
        alone = G.trak_credit(TRAK, [parts[i]], windows)
        assert torch.equal(alone, TRAK.author_trak([mm], windows, texts, 64, seed=100 + i)), "a member alone differs"
    assert not torch.equal(one, together)
    print("4. TRAK in two steps equals trak.author_trak: one model, three models, each of the three alone")


if __name__ == "__main__":
    for test in (test_product, test_reference, test_resume, test_trak):
        test()
    print("grad_rerun checks passed")
