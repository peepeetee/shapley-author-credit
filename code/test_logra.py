"""Checks logra.py. Run: python test_logra.py

1. The tapped forward pass gives the model's own logits.
2. LoGra's projected gradient (Eq. 6, built from projected activations) equals the full weight gradient
   projected afterwards, P_in dW P_out^T: the identity LoGra relies on.
3. On softmax regression (one linear layer, convex with an L2 penalty), LoGra's predicted credit matches
   retraining without each group, at full rank and, less closely, after PCA projection to fewer dimensions.
"""
import torch
import torch.nn.functional as F

from logra import logra_credit, make_projections, projected_gradients, tapped_forward, window_losses
from model import BATCH, CTX, VOCAB, BatchedTinyGPT

torch.manual_seed(0)


def test_forward_matches():
    model = BatchedTinyGPT(1)
    idx = torch.randint(VOCAB, (3, CTX))
    assert torch.allclose(tapped_forward(model, idx, lambda n, i, o: o), model(idx[None])[0], atol=1e-5)


def test_projection_identity():
    model = BatchedTinyGPT(1)
    x = torch.randint(VOCAB, (2, CTX + 1))
    projections = make_projections(model, x, 6, 5, init="random", generator=torch.Generator().manual_seed(1))
    got = projected_gradients(model, x, projections)
    weights = {"0.qkv": model.layers[0]["qkv_w"], "2.fc": model.layers[2]["fc_w"], "head": model.head}
    for w_index in range(2):
        loss = window_losses(tapped_forward(model, x[w_index:w_index + 1, :-1], lambda n, i, o: o),
                             x[w_index:w_index + 1])[0]
        grads = torch.autograd.grad(loss, list(weights.values()))
        for (name, _), dw in zip(weights.items(), grads):
            p_in, p_out = projections[name]
            want = (p_in @ dw[0] @ p_out.T).flatten()
            assert torch.allclose(got[name][w_index], want, atol=1e-6, rtol=1e-4), name


def test_matches_retraining():
    """Softmax regression is one linear layer (T = 1), so LoGra applies to it exactly. With an L2 penalty it is
    convex, and retraining without each group is the ground truth, as in test_influence.py."""
    g = torch.Generator().manual_seed(0)
    d, c, reg = 6, 4, 0.05
    true_w = torch.randn(d, c, generator=g, dtype=torch.float64)
    xs = [torch.randn(80, d, generator=g, dtype=torch.float64) + s for s in (0.0, 0.8, -0.8, 1.5)]
    ys = [torch.multinomial(torch.softmax(x @ true_w, 1), 1, generator=g)[:, 0] for x in xs]
    sizes = torch.tensor([len(x) for x in xs], dtype=torch.float64)
    weights = (sizes / sizes.sum()).tolist()
    tests = torch.randn(10, d, generator=g, dtype=torch.float64) + 0.4
    test_y = torch.randint(c, (10,), generator=g)

    def fit(keep):
        w = torch.zeros(d * c, dtype=torch.float64, requires_grad=True)
        total = sum(weights[i] for i in keep)
        for _ in range(30):  # Newton's method
            obj = sum(weights[i] / total * F.cross_entropy(xs[i] @ w.view(d, c), ys[i]) for i in keep)
            obj = obj * total + reg / 2 * (w @ w)  # the same per-group weights as the full objective
            grad = torch.autograd.grad(obj, w, create_graph=True)[0]
            hess = torch.stack([torch.autograd.grad(grad[j], w, retain_graph=True)[0] for j in range(d * c)])
            with torch.no_grad():
                w -= torch.linalg.solve(hess, grad)
        return w.detach().view(d, c)

    def dy(x, y, w):  # loss gradient at the layer's output: softmax minus one-hot
        return torch.softmax(x @ w, 1) - F.one_hot(y, c).double()

    w = fit(range(4))
    actual = torch.stack([F.cross_entropy(tests @ fit([j for j in range(4) if j != i]), test_y, reduction="none")
                          - F.cross_entropy(tests @ w, test_y, reduction="none") for i in range(4)])
    x_all, y_all = torch.cat(xs), torch.cat(ys)
    index = torch.cat([torch.full((len(x),), i) for i, x in enumerate(xs)])
    def top(cov, k):  # LoGra's PCA initialisation: top-k eigenvectors of an uncentered covariance, as rows
        return torch.linalg.eigh(cov)[1][:, -k:].T

    grads_out = dy(x_all, y_all, w)
    for k_in, k_out, want in ((d, c, 0.9), (4, 3, 0.8)):
        p_in, p_out = top(x_all.T @ x_all, k_in), top(grads_out.T @ grads_out, k_out)
        project = lambda x, y: torch.einsum("bi,bj->bij", x @ p_in.T, dy(x, y, w) @ p_out.T).flatten(1)  # noqa: E731
        predicted = logra_credit({"layer": project(x_all, y_all)}, index, weights,
                                 {"layer": project(tests, test_y)}, damping=reg)
        corr = torch.corrcoef(torch.stack([predicted.flatten(), actual.flatten()]))[0, 1]
        print(f"LoGra with k = {k_in} x {k_out} of {d} x {c}: correlation with retraining {corr:.3f}")
        assert corr > want


if __name__ == "__main__":
    test_forward_matches()
    test_projection_identity()
    test_matches_retraining()
    print("LoGra checks passed")
