"""Author-level LoGra (Choe et al. 2024, Sec. 3.1): influence functions in a small projected gradient space.

A linear layer's weight gradient for one window is a sum over positions of  x_t (outer) dy_t,  the layer's
input and the loss gradient at its output (Eq. 5). LoGra projects each side first, with P_in (k_in x n_in)
and P_out (k_out x n_out), so the window's projected gradient is  sum_t (P_in x_t) (outer) (P_out dy_t)
(Eq. 6): a k_in x k_out matrix per layer instead of the full n_in x n_out gradient. P_in and P_out are the
top eigenvectors of the uncentered input and output-gradient covariances ("PCA" initialisation, Sec. 3.2),
or random ("random" initialisation).

The Hessian in the projected space is the projected gradients' covariance over training windows (the
empirical Fisher), one block per layer, with damping 0.1 x its mean eigenvalue. As in influence.py, an
author's predicted leave-one-out credit for an output is the rise in the output's loss from removing that
author:  w_i * g_o . (F + damping)^-1 g_i,  with g_i the mean projected gradient of author i's windows.

Caution, seen on a synthetic run (Nov 1, 2026): on outputs the model sampled itself, LoGra's credit was
noise (correlation 0.13 with leave-one-out retraining), but on real held-out text it tracked leave-one-out
retraining closely (0.92). A likely reason: for text drawn from the model itself, the expected gradient of its
log-likelihood is zero, so each output's gradient is mostly sampling noise. analyse.py reports both.

This re-implements LoGra's projection directly on model.py's weights, rather than through the LogIX
library, because BatchedTinyGPT uses batched matrix products that LogIX's layer hooks do not see.
"""
import torch
import torch.nn.functional as F

from model import DIM, HEADS, VOCAB


def tapped_forward(model, idx, tap):
    """Model slot 0 of a BatchedTinyGPT on idx (b, t), calling tap(name, input, output) at every linear layer.
    Gives the same logits as model(idx[None])[0]."""
    b, t = idx.shape

    def lin(name, x, w, bias=None):
        return tap(name, x, x @ w if bias is None else x @ w + bias)

    def ln(x, w, bias):
        return F.layer_norm(x, (DIM,)) * w + bias

    x = model.tok[0][idx] + model.pos[0, :t]
    for i, p in enumerate(model.layers):
        q, k, v = lin(f"{i}.qkv", ln(x, p["ln1_w"][0], p["ln1_b"][0]), p["qkv_w"][0], p["qkv_b"][0]).split(DIM, 2)
        q, k, v = (z.view(b, t, HEADS, DIM // HEADS).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, DIM)
        x = x + lin(f"{i}.proj", y, p["proj_w"][0], p["proj_b"][0])
        h = F.gelu(lin(f"{i}.fc", ln(x, p["ln2_w"][0], p["ln2_b"][0]), p["fc_w"][0], p["fc_b"][0]))
        x = x + lin(f"{i}.out", h, p["out_w"][0], p["out_b"][0])
    return lin("head", ln(x, model.lnf_w[0], model.lnf_b[0]), model.head[0])


def window_losses(logits, x, start=0):
    """Each window's mean next-character loss from position `start` on: shape (b,)."""
    losses = F.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction="none")
    return losses.view(len(x), -1)[:, start:].mean(1)


def activations(model, x, start=0):
    """Every linear layer's inputs and per-window output gradients for windows x (b, t+1)."""
    taps = {}

    def tap(name, inp, out):
        taps[name] = (inp.detach(), out)
        return out

    loss = window_losses(tapped_forward(model, x[:, :-1], tap), x, start)
    # Windows do not interact, so the summed loss's gradient at each output is every window's own gradient.
    grads = torch.autograd.grad(loss.sum(), [out for _, out in taps.values()])
    return {name: (inp, g) for (name, (inp, _)), g in zip(taps.items(), grads)}


def projected_gradients(model, x, projections, start=0, at_once=64):
    """LoGra's per-window projected gradients (Eq. 6): {layer: (b, k_in * k_out)}."""
    out = {name: [] for name in projections}
    for chunk in x.split(at_once):
        for name, (inp, dy) in activations(model, chunk, start).items():
            p_in, p_out = projections[name]
            out[name].append(torch.einsum("bti,btj->bij", inp @ p_in.T, dy @ p_out.T).flatten(1))
    return {name: torch.cat(g) for name, g in out.items()}


def make_projections(model, x, k_in, k_out, init="pca", generator=None, at_once=64):
    """P_in and P_out for every linear layer: top eigenvectors of the uncentered covariances of its inputs
    and output gradients over windows x (KFAC's two factors), or random Gaussian rows."""
    cov = {}
    for chunk in x.split(at_once):
        for name, (inp, dy) in activations(model, chunk).items():
            a, g = inp.flatten(0, 1).double(), dy.flatten(0, 1).double()
            c_in, c_out = cov.get(name, (0, 0))
            cov[name] = (c_in + a.T @ a, c_out + g.T @ g)
    projections = {}
    for name, (c_in, c_out) in cov.items():
        sides = []
        for c, k in ((c_in, k_in), (c_out, k_out)):
            k = min(k, len(c))
            if init == "pca":
                sides.append(torch.linalg.eigh(c)[1][:, -k:].T.flip(0))  # top-k eigenvectors as rows
            else:
                sides.append(torch.randn(k, len(c), generator=generator, dtype=c.dtype, device=c.device) / k ** 0.5)
        projections[name] = tuple(s.to(x.device, torch.get_default_dtype()) for s in sides)
    return projections


def logra_credit(train_grads, group_index, group_weights, output_grads, damping_ratio=0.1, damping=None):
    """Predicted leave-one-out credit (groups, outputs) from projected gradients, one Fisher block per layer.

    train_grads[layer]:  (windows, k) projected gradients of training windows
    group_index:         (windows,) which author each window belongs to
    output_grads[layer]: (outputs, k) projected gradients of the outputs' losses
    damping:             a fixed damping (e.g. an L2 penalty's strength) instead of damping_ratio x mean eigenvalue
    """
    groups = len(group_weights)
    credit = 0
    for name, g in train_grads.items():
        g = g.double()
        fisher = g.T @ g / len(g)
        lam = damping_ratio * fisher.diagonal().mean() if damping is None else damping
        means = torch.stack([g[group_index == i].mean(0) for i in range(groups)])
        solved = torch.linalg.solve(fisher + lam * torch.eye(len(fisher), dtype=g.dtype, device=g.device),
                                    means.T)  # (k, groups)
        credit = credit + solved.T @ output_grads[name].double().T
    return torch.as_tensor(group_weights, dtype=torch.float64, device=credit.device)[:, None] * credit


def author_logra(model, author_windows, outputs, prompt=32, k_in=16, k_out=16, init="pca", seed=0):
    """LoGra credit for a one-model BatchedTinyGPT fine-tuned on all authors; arguments as in
    influence.author_influence. Authors are weighted by their sample sizes."""
    windows = torch.cat(author_windows).long()
    group_index = torch.cat([torch.full((len(w),), i, device=windows.device) for i, w in enumerate(author_windows)])
    generator = torch.Generator(device=windows.device).manual_seed(seed)
    projections = make_projections(model, windows, k_in, k_out, init, generator)
    train = projected_gradients(model, windows, projections)
    out = projected_gradients(model, outputs.long(), projections, start=prompt - 1)
    sizes = torch.tensor([len(w) for w in author_windows], dtype=torch.float64)
    return logra_credit(train, group_index, (sizes / sizes.sum()).tolist(), out).cpu()
