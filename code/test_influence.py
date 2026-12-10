"""Checks influence.py where influence functions should match retraining: L2-regularised logistic
regression, a convex model (Koh & Liang 2017, Sec. 4.1, Fig. 2). Run: python test_influence.py"""
import torch
import torch.nn.functional as F

from influence import influence_credit

torch.manual_seed(0)
d, reg = 5, 0.05
groups = [torch.randn(60, d) + shift for shift in (0.0, 1.0, -1.0, 2.0)]
true_w = torch.randn(d)
labels = [(torch.rand(len(x)) < torch.sigmoid(x @ true_w)).double() for x in groups]
groups = [x.double() for x in groups]
weights = [len(x) / sum(len(g) for g in groups) for x in groups]
tests = torch.randn(8, d).double() + 0.5
test_labels = (torch.rand(8) < 0.5).double()


def group_loss(w, i):
    return F.binary_cross_entropy_with_logits(groups[i] @ w, labels[i])


def objective(w, keep):
    return sum(weights[i] * group_loss(w, i) for i in keep) + reg / 2 * (w @ w)


def fit(keep):
    w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    for _ in range(30):  # Newton's method: the objective is convex
        g = torch.autograd.grad(objective(w, keep), w, create_graph=True)[0]
        h = torch.stack([torch.autograd.grad(g[j], w, retain_graph=True)[0] for j in range(d)])
        with torch.no_grad():
            w -= torch.linalg.solve(h, g)
    return w.detach().requires_grad_(True)


def test_matches_retraining():
    everyone = range(len(groups))
    w = fit(everyone)
    out_loss = [lambda o=o: F.binary_cross_entropy_with_logits(tests[o] @ w, test_labels[o]) for o in range(8)]
    predicted = influence_credit([w], lambda: objective(w, everyone), [lambda i=i: group_loss(w, i) for i in everyone],
                                 weights, out_loss, damping=0.0)
    actual = torch.zeros_like(predicted)
    for i in everyone:
        w_minus = fit([j for j in everyone if j != i])
        for o in range(8):
            with torch.no_grad():
                actual[i, o] = (F.binary_cross_entropy_with_logits(tests[o] @ w_minus, test_labels[o])
                                - F.binary_cross_entropy_with_logits(tests[o] @ w, test_labels[o]))
    corr = torch.corrcoef(torch.stack([predicted.flatten(), actual.flatten()]))[0, 1]
    print(f"correlation with retraining {corr:.3f}; largest change predicted {predicted.abs().max():.3f}, "
          f"actual {actual.abs().max():.3f}")
    assert corr > 0.95 and torch.sign(predicted).eq(torch.sign(actual)).double().mean() > 0.85


def test_gauss_newton_path():
    """author_influence's Gauss-Newton product must equal the exact Hessian's when the logits are linear in
    the trained parameters: train only the output head of a small random BatchedTinyGPT."""
    from influence import author_influence
    from model import BatchedTinyGPT
    torch.manual_seed(1)
    model = BatchedTinyGPT(1).double()
    for name, p in model.named_parameters():
        p.requires_grad_(name == "head")
    windows = [torch.randint(0, 96, (6, 17)) for _ in range(3)]
    outputs = torch.randint(0, 96, (4, 40))
    ggn = author_influence(model, windows, outputs, prompt=16, damping=0.01, iters=300, curvature="ggn")
    hessian = author_influence(model, windows, outputs, prompt=16, damping=0.01, iters=300, curvature="hessian")
    gap = (ggn - hessian).abs().max() / hessian.abs().max()
    print(f"Gauss-Newton vs Hessian on a linear head: largest relative gap {gap:.2e}")
    assert gap < 1e-4


if __name__ == "__main__":
    test_matches_retraining()
    test_gauss_newton_path()
    print("influence check passed")
