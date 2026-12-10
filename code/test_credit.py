"""Checks credit.py on games whose answers are known. Run: python test_credit.py"""
import itertools
import math

import torch

from credit import (effort_curve, leave_one_out, mean_ci, merge_authors, misallocated, monte_carlo_shapley,
                    shapley, shares, top_author_agreement, total_credit)

torch.manual_seed(0)


def table(n, value):
    """Utility table from a function of the set of authors in each coalition."""
    return torch.tensor([value({i for i in range(n) if mask >> i & 1}) for mask in range(1 << n)],
                        dtype=torch.float64)


def brute_force_shapley(utility, n):
    credits = torch.zeros(n, dtype=torch.float64)
    for order in itertools.permutations(range(n)):
        mask = 0
        for i in order:
            credits[i] += utility[mask | 1 << i] - utility[mask]
            mask |= 1 << i
    return credits / math.factorial(n)


def close(a, b, tol=1e-9):
    return torch.allclose(torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64),
                          atol=tol, rtol=0)


def test_matches_brute_force():
    n = 5
    u = torch.rand(1 << n, dtype=torch.float64)
    u[0] = 0
    assert close(shapley(u), brute_force_shapley(u, n))


def test_additive_game():
    values = [3.0, 1.0, 0.5, 2.0]
    u = table(4, lambda s: sum(values[i] for i in s))
    assert close(shapley(u), values) and close(leave_one_out(u), values)
    estimates, _ = monte_carlo_shapley(u, 3)
    assert close(estimates[-1], values)  # in an additive game every order gives the exact answer


def test_efficiency_and_symmetry():
    n = 6
    u = torch.rand(1 << n, dtype=torch.float64)
    u[0] = 0
    assert close(shapley(u).sum(), u[-1] - u[0])
    swap = torch.tensor([m ^ 0b11 if (m & 1) != (m >> 1 & 1) else m for m in range(1 << n)])
    symmetric = (u + u[swap]) / 2  # authors 0 and 1 now play identical roles
    phi = shapley(symmetric)
    assert close(phi[0], phi[1])


def test_duplicates():
    # Ghorbani & Zou's example: two exact copies. Leave-one-out gives each 0; Shapley splits the credit.
    u = table(3, lambda s: (1.0 if s & {0, 1} else 0.0) + (0.5 if 2 in s else 0.0))
    assert close(leave_one_out(u), [0, 0, 0.5])
    assert close(shapley(u), [0.5, 0.5, 0.5])


def test_splitting_can_raise_credit():
    # Austen's two halves (0, 1) and another author (2) are all substitutes for one style.
    u = table(3, lambda s: 1.0 if s else 0.0)
    pooled, players = merge_authors(u, 0, 1)
    assert players == [0, 2]
    assert close(shapley(u)[:2].sum(), 2 / 3) and close(shapley(pooled)[0], 1 / 2)
    additive = table(4, lambda s: sum([1.0, 2.0, 3.0, 4.0][i] for i in s))
    merged, players = merge_authors(additive, 1, 3)
    assert players == [0, 1, 2] and close(shapley(merged), [1.0, 6.0, 3.0])


def test_monte_carlo_converges_and_counts_models():
    n = 5
    u = torch.rand(1 << n, dtype=torch.float64)
    u[0] = 0
    estimates, cost = monte_carlo_shapley(u, 4000, torch.Generator().manual_seed(1))
    assert close(estimates[-1], shapley(u), tol=0.02)
    assert cost[0] == n and cost[-1] == (1 << n) - 1 and all(a <= b for a, b in zip(cost, cost[1:]))


def test_metrics():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0])
    assert close(misallocated(a, a), 0) and close(misallocated(a, b), 1)
    assert close(shares(torch.tensor([2.0, -1.0, 2.0])), [0.5, 0, 0.5])
    per_output = torch.tensor([[1.0, 0.0], [0.0, 2.0]])  # 2 authors x 2 outputs
    assert close(top_author_agreement(per_output, per_output.flip(1)), 0)
    assert close(total_credit(per_output), [1.0, 2.0])


def test_per_output_columns():
    n, k = 4, 3
    u = torch.rand(1 << n, k, dtype=torch.float64)
    u[0] = 0
    phi = shapley(u)
    assert phi.shape == (n, k) and close(phi[:, 1], shapley(u[:, 1].contiguous()))


def test_effort_curve():
    n = 6
    u = torch.rand(1 << n, dtype=torch.float64)
    u[0] = 0
    curve = effort_curve(u, [n - 1, n, 4 * n, (1 << n) - 1], repeats=20)
    assert torch.isnan(curve[0]) and curve[1] > curve[2] > curve[3] >= 0


def test_mean_ci():
    mean, half = mean_ci(torch.tensor([1.0, 2.0, 3.0]))
    assert close(mean, 2.0) and close(half, 4.303 * 1.0 / math.sqrt(3), tol=1e-6)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"all {len(tests)} checks passed")
