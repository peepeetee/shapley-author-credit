"""Author-level influence functions (Koh & Liang 2017): predict leave-one-out credit without retraining.

Removing author i, whose text is a fraction w_i of the training data, moves the parameters by about
w_i H^-1 g_i, so an output's loss rises by about  w_i * g_o . H^-1 g_i,  where g_o and g_i are the gradients
of the output's loss and of author i's mean training loss, and H is the Hessian of the training loss.
That rise is the predicted leave-one-out credit in the same units as the utility table (log-likelihood).
H^-1 v is found by conjugate gradient on Hessian-vector products, with damping because the network is
not convex (Koh & Liang Sec. 4.2).
"""
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def flat_grad(loss, params, create_graph=False):
    grads = torch.autograd.grad(loss, params, create_graph=create_graph)
    return torch.cat([g.reshape(-1) for g in grads])


def conjugate_gradient(apply, v, iters=100, rtol=1e-6):
    """Solve A x = v for a symmetric positive-definite A given as apply(x). Returns (x, relative residual).
    Stops early on negative curvature (p.Ap <= 0), which means A is not positive definite."""
    x = torch.zeros_like(v)
    r = v.clone()
    p = r.clone()
    rs = r @ r
    for _ in range(iters):
        ap = apply(p)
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
    return x, float(rs.sqrt() / v.norm().clamp(min=1e-300))


def inverse_hvp(train_loss, params, v, damping=0.01, iters=100, tol=1e-10):
    """Solve (H + damping I) x = v by conjugate gradient on Hessian-vector products of train_loss()."""
    grad = flat_grad(train_loss(), params, create_graph=True)

    def apply(x):
        hx = torch.autograd.grad(grad @ x, params, retain_graph=True)
        return torch.cat([h.reshape(-1) for h in hx]) + damping * x

    return conjugate_gradient(apply, v, iters)[0]


def influence_credit(params, train_loss, group_losses, group_weights, output_losses, damping=0.01, iters=100,
                     apply=None):
    """Predicted leave-one-out credit, shape (groups, outputs). H is symmetric, so one solve per author
    (s_i = H^-1 g_i) serves every output.

    train_loss():       the weighted training loss sum_i w_i * group_losses[i]() at the trained parameters
    group_losses[i]():  author i's mean training loss
    output_losses[o](): output o's loss (negative log-likelihood)
    apply(x):           optional curvature-vector product (H + damping I) x to use instead of the Hessian's
    """
    def solve(v):
        if apply is None:
            return inverse_hvp(train_loss, params, v, damping, iters)
        return conjugate_gradient(apply, v, iters)[0]

    solved = torch.stack([solve(flat_grad(f(), params).detach()) for f in group_losses])
    output_grads = torch.stack([flat_grad(f(), params).detach() for f in output_losses])
    return torch.as_tensor(group_weights, dtype=solved.dtype, device=solved.device)[:, None] * (solved @ output_grads.T)


def author_influence(model, author_windows, outputs, prompt=32, damping=0.01, iters=100, curvature="ggn"):
    """Influence credit for a one-model BatchedTinyGPT fine-tuned on all authors.

    author_windows[i]: a sample of author i's training windows, (count, context + 1) character codes
    outputs:           (k, length) outputs; only characters after `prompt` are scored, as in coalitions.py
    curvature:         "ggn" (default) uses the Gauss-Newton matrix, which is positive semi-definite, so
                       conjugate gradient converges; "hessian" uses the exact Hessian, which is indefinite in
                       this network, and conjugate gradient on it gave unstable answers (Nov 2, 2026)
    Authors are weighted by their sample sizes, so pass samples in proportion to each author's text.
    """
    import torch.nn.functional as F
    params = [p for p in model.parameters() if p.requires_grad]

    def nll(x, start=0):
        logits = model(x[None, :, :-1])[0]
        losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
        return losses.view(len(x), -1)[:, start:].mean()

    sizes = torch.tensor([len(w) for w in author_windows], dtype=torch.float64)
    weights = (sizes / sizes.sum()).tolist()
    group_losses = [lambda w=w: nll(w.long()) for w in author_windows]
    train_loss = lambda: sum(wt * f() for wt, f in zip(weights, group_losses))  # noqa: E731
    output_losses = [lambda o=o: nll(o.long()[None], prompt - 1) for o in outputs]
    # Hessian-vector products need a second derivative of attention, which only the plain kernel provides.
    with sdpa_kernel(SDPBackend.MATH):
        apply = None
        if curvature == "ggn":
            # Gauss-Newton: J^T S J, with J the Jacobian of the logits and S the softmax cross-entropy's
            # Hessian in the logits, weighted per token so that it matches train_loss.
            windows = torch.cat([w.long() for w in author_windows])
            tokens = windows.shape[1] - 1
            token_weight = torch.cat([torch.full((len(w) * tokens,), wt / (len(w) * tokens))
                                      for w, wt in zip(author_windows, weights)]).to(windows.device)
            logits = model(windows[None, :, :-1])[0].reshape(-1, model.head.shape[-1])
            probs = torch.softmax(logits, -1).detach()
            dummy = torch.zeros_like(logits, requires_grad=True)
            jt_dummy = torch.cat([g.reshape(-1) for g in
                                  torch.autograd.grad(logits, params, dummy, create_graph=True)])

            def apply(x):
                jx = torch.autograd.grad(jt_dummy, dummy, x, retain_graph=True)[0]
                sjx = (probs * jx - probs * (probs * jx).sum(-1, keepdim=True)) * token_weight.to(jx.dtype)[:, None]
                out = torch.autograd.grad(logits, params, sjx, retain_graph=True)
                return torch.cat([o.reshape(-1) for o in out]) + damping * x

        return influence_credit(params, train_loss, group_losses, weights, output_losses, damping, iters, apply)
