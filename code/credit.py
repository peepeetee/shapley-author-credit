"""Credit calculations for the crediting-data-authors study, run on a table of trained models.

A coalition is a bitmask over the n authors: bit i is set when author i's books were in that model's
fine-tuning data. utility[mask] is what that model gains on the outputs being credited, for example the
outputs' log-likelihood under it minus their log-likelihood under the base model, so utility[0] = 0
(the empty coalition is the base model itself).

utility is a tensor of shape (2**n,) for one score per coalition, or (2**n, k) to score k outputs
separately. Credit functions return shape (n,) or (n, k) to match. Only PyTorch is needed.

    python test_credit.py     # checks every function on games with known answers
"""
import math

import torch

# Two-sided 95% critical values of Student's t, by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
       18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}


def n_authors(utility):
    size = utility.shape[0]
    n = size.bit_length() - 1
    if size != 1 << n:
        raise ValueError(f"utility has {size} rows, but it needs one per coalition: 2**n rows")
    return n


def coalition_sizes(n):
    masks = torch.arange(1 << n)
    return sum((masks >> i) & 1 for i in range(n))


def _broadcast(weights, like):
    return weights.view(-1, *[1] * (like.dim() - 1))


def shapley(utility):
    """Exact Shapley value: each author's gain from joining, averaged over every coalition of the others,
    with each coalition size weighted equally (Ghorbani & Zou 2019, eq. 1). Needs all 2**n models."""
    n = n_authors(utility)
    masks, sizes = torch.arange(1 << n), coalition_sizes(n)
    # A coalition S of the other authors has weight |S|! (n-1-|S|)! / n! = 1 / (n * C(n-1, |S|)).
    weight = torch.tensor([1 / (n * math.comb(n - 1, s)) for s in range(n)], dtype=utility.dtype)
    credits = []
    for i in range(n):
        without = masks[(masks >> i) & 1 == 0]
        gain = utility[without | (1 << i)] - utility[without]
        credits.append((_broadcast(weight[sizes[without]], gain) * gain).sum(0))
    return torch.stack(credits)


def leave_one_out(utility):
    """Each author's gain as the last to join: the full model minus the model without them.
    Needs n + 1 models (the full model and one per author)."""
    n = n_authors(utility)
    full = (1 << n) - 1
    return torch.stack([utility[full] - utility[full ^ (1 << i)] for i in range(n)])


def pay_by_volume(sizes, revenue=1.0):
    """Credit in proportion to how much text each author contributed."""
    sizes = torch.as_tensor(sizes, dtype=torch.float64)
    return revenue * sizes / sizes.sum()


def monte_carlo_shapley(utility, orders, generator=None, truncate=None):
    """Permutation-sampling estimate of Shapley (Ghorbani & Zou 2019, Sec. 3), replayed from the trained models.

    Each random order adds the authors one at a time and credits each with the gain when they join.
    Returns (estimates, cost): estimates[t] is the estimate after t + 1 orders, and cost[t] is how many
    distinct models it has needed by then (the shared base model is not counted), i.e. its retraining cost.

    truncate: if set, stop an order once the coalition's mean utility is within this fraction of the full
    model's (Ghorbani & Zou's truncated Monte Carlo); the remaining authors gain 0 and need no models.
    """
    n = n_authors(utility)
    full = (1 << n) - 1
    total = torch.zeros((n,) + utility.shape[1:], dtype=utility.dtype)
    used, estimates, cost = set(), [], []
    target = float(utility[full].mean())
    if truncate is not None:
        used.add(full)  # truncation compares against the full model, so it must be trained
    for t in range(1, orders + 1):
        mask, previous = 0, utility[0]
        for i in torch.randperm(n, generator=generator).tolist():
            if truncate is not None and abs(target - float(previous.mean())) <= truncate * abs(target):
                break
            mask |= 1 << i
            used.add(mask)
            total[i] += utility[mask] - previous
            previous = utility[mask]
        estimates.append(total / t)
        cost.append(len(used))
    return torch.stack(estimates), cost


def total_credit(credits):
    """Credit summed over outputs, which is what revenue sharing pays on."""
    return credits.sum(-1) if credits.dim() > 1 else credits


def shares(credits):
    """Each author's share of the revenue: negative credit is paid as 0 and the rest scaled to sum to 1.
    If no author has positive credit, the revenue is split equally."""
    paid = credits.clamp(min=0)
    total = paid.sum(0, keepdim=True)
    equal = torch.full_like(paid, 1 / credits.shape[0])
    return torch.where(total > 0, paid / total.clamp(min=1e-300), equal)


def misallocated(credits, reference):
    """Fraction of revenue a method pays to the wrong authors: half the L1 distance between the two share
    vectors, from 0 (same split as the reference) to 1."""
    return 0.5 * (shares(credits) - shares(reference)).abs().sum(0)


def credit_ratio(credits, reference):
    """Each author's share under the method divided by their share under the reference.
    1 is fair; below 1 means under-credited. Pass total_credit(...) to compare revenue."""
    return shares(credits) / shares(reference)


def top_author_agreement(credits, reference):
    """Fraction of outputs (columns) for which the method names the same top author as the reference."""
    return (credits.argmax(0) == reference.argmax(0)).double().mean()


def effort_curve(utility, budgets, repeats=50, seed=0, max_orders=2000, truncate=None):
    """Monte Carlo Shapley's revenue error at each budget of retrained models.

    For each budget, the estimate uses as many orders as fit within it. Returns the mean misallocated
    fraction over `repeats` runs (NaN where even one order exceeds the budget). Compare with
    misallocated(total_credit(leave_one_out(u)), total_credit(shapley(u))) at a budget of n + 1.
    """
    reference = total_credit(shapley(utility))
    generator = torch.Generator().manual_seed(seed)
    errors = torch.zeros(len(budgets), dtype=torch.float64)
    counts = torch.zeros(len(budgets), dtype=torch.float64)
    for _ in range(repeats):
        estimates, cost = monte_carlo_shapley(utility, max_orders, generator, truncate)
        for b, budget in enumerate(budgets):
            fits = [t for t, c in enumerate(cost) if c <= budget]
            if fits:
                errors[b] += misallocated(total_credit(estimates[fits[-1]]), reference)
                counts[b] += 1
    return torch.where(counts > 0, errors / counts.clamp(min=1), torch.full_like(errors, float("nan")))


def merge_authors(utility, i, j):
    """The game in which authors i and j claim jointly, as one player: only coalitions holding both or
    neither of them remain. Returns (table over n - 1 players, original author for each player); the
    merged player sits where i was. Shapley on the result versus shapley(utility)[i] + [j] shows how
    pooling (or, read the other way, splitting) changes their credit."""
    n = n_authors(utility)
    if i == j:
        raise ValueError("merge two different authors")
    players = [a for a in range(n) if a != j]
    new_masks = torch.arange(1 << (n - 1))
    old_masks = torch.zeros_like(new_masks)
    for position, author in enumerate(players):
        bit = (new_masks >> position) & 1
        old_masks |= bit << author
        if author == i:
            old_masks |= bit << j
    return utility[old_masks], players


def mean_ci(values):
    """Mean over seeds (dim 0) and the half-width of its 95% t-interval (NaN with one seed)."""
    k = values.shape[0]
    mean = values.mean(0)
    if k < 2:
        return mean, torch.full_like(mean, float("nan"))
    df = k - 1
    t = T95.get(df) or T95[max(d for d in T95 if d <= df)] if df <= 30 else 1.96
    return mean, t * values.std(0, unbiased=True) / math.sqrt(k)
