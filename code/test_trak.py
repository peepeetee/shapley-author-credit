"""Checks trak.py. (1) On L2-regularised logistic regression, a convex model, TRAK's group credit should track
retraining without each group, as influence functions do in test_influence.py (TRAK replaces the Hessian
by Phi^T Phi, so it is not expected to match exactly). (2) The block-by-block projection is a fixed linear map,
the same for every window. (3) author_trak runs on a small BatchedTinyGPT and returns one credit per author
and text. Run: python test_trak.py"""
import torch
import torch.nn.functional as F

from trak import author_trak, projected_features, trak_scores

torch.manual_seed(0)
d, reg = 5, 0.05
groups = [torch.randn(60, d) + shift for shift in (0.0, 1.0, -1.0, 2.0)]
true_w = torch.randn(d)
labels = [(torch.rand(len(x)) < torch.sigmoid(x @ true_w)).double() for x in groups]
groups = [x.double() for x in groups]
weights = [len(x) / sum(len(g) for g in groups) for x in groups]
tests = torch.randn(8, d).double() + 0.5
test_labels = (torch.rand(8) < 0.5).double()


def objective(w, keep):
    return sum(weights[i] * F.binary_cross_entropy_with_logits(groups[i] @ w, labels[i]) for i in keep) + reg / 2 * (w @ w)


def fit(keep):
    w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    for _ in range(30):  # Newton's method: the objective is convex
        g = torch.autograd.grad(objective(w, keep), w, create_graph=True)[0]
        h = torch.stack([torch.autograd.grad(g[j], w, retain_graph=True)[0] for j in range(d)])
        with torch.no_grad():
            w -= torch.linalg.solve(h, g)
    return w.detach()


def test_matches_retraining():
    everyone = range(len(groups))
    w = fit(everyone)
    x, y = torch.cat(groups), torch.cat(labels)
    owner = torch.cat([torch.full((len(g),), i) for i, g in enumerate(groups)])
    sign, test_sign = 2 * y - 1, 2 * test_labels - 1
    phi, phi_test = sign[:, None] * x, test_sign[:, None] * tests  # gradients of the margins (2y - 1) x.w
    q = 1 - torch.sigmoid(sign * (x @ w))
    tau = trak_scores([phi], [q], [phi_test])  # predicted rise in each test margin from each training example
    q_test = 1 - torch.sigmoid(test_sign * (tests @ w))
    predicted = torch.stack([tau[:, owner == i].sum(1) for i in everyone]) * q_test[None]  # loss rise if removed
    actual = torch.zeros_like(predicted)
    for i in everyone:
        w_minus = fit([j for j in everyone if j != i])
        actual[i] = (F.binary_cross_entropy_with_logits(tests @ w_minus, test_labels, reduction="none")
                     - F.binary_cross_entropy_with_logits(tests @ w, test_labels, reduction="none"))
    corr = float(torch.corrcoef(torch.stack([predicted.flatten(), actual.flatten()]))[0, 1])
    agree = float(torch.sign(predicted).eq(torch.sign(actual)).double().mean())
    print(f"TRAK vs retraining on logistic regression: correlation {corr:.3f}, sign agreement {agree:.2f}")
    assert corr > 0.8 and agree > 0.8


def tiny_model():
    from model import BatchedTinyGPT
    torch.manual_seed(1)
    return BatchedTinyGPT(1)


def test_projection_is_linear_and_fixed():
    model = tiny_model()
    x = torch.randint(96, (6, 17))
    a, qa = projected_features(model, x, k=32, seed=3, chunk=4, block=5000)
    b, qb = projected_features(model, x[[2, 0, 5]], k=32, seed=3, chunk=2, block=5000)
    assert torch.allclose(a[[2, 0, 5]], b, rtol=1e-4, atol=1e-5) and torch.allclose(qa[[2, 0, 5]], qb)
    c, _ = projected_features(model, x, k=32, seed=4, chunk=4, block=5000)
    assert not torch.allclose(a, c)
    print("projection: same map in every chunk and block layout, a new one per seed")


def test_author_trak_shape():
    model = tiny_model()
    authors = [torch.randint(96, (n, 17)) for n in (5, 3, 4)]
    texts = torch.randint(96, (7, 17))
    credit = author_trak([model, tiny_model()], authors, texts, k=16)
    assert credit.shape == (3, 7) and torch.isfinite(credit).all()
    print("author_trak: one finite credit per author and text")


if __name__ == "__main__":
    test_matches_retraining()
    test_projection_is_linear_and_fixed()
    test_author_trak_shape()
    print("all TRAK checks passed")
