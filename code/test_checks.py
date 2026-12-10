"""Checks checks.py's measures on hand-made credit tables. Run: python test_checks.py"""
import torch

from checks import column_shares, per_output_misallocated, recovery


def test_recovery_and_ties():
    owner = torch.tensor([0, 1, 2])
    c = torch.tensor([[5., 0., 1.], [1., 3., 1.], [0., 1., 1.]], dtype=torch.float64)
    top, share = recovery(c, owner)
    # output 0: author 0 top (hit); output 1: author 1 top (hit); output 2: three-way tie, a third of a hit
    assert abs(top - (1 + 1 + 1 / 3) / 3) < 1e-6, top  # recovery() computes the tie share in float32
    assert abs(share - (5 / 6 + 3 / 4 + 1 / 3) / 3) < 1e-12, share
    flat = torch.ones(3, 3, dtype=torch.float64)
    assert abs(recovery(flat, owner)[0] - 1 / 3) < 1e-6  # a constant method scores chance, not author 0's rate


def test_per_output_misallocated():
    truth = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.float64)
    assert per_output_misallocated(truth, truth) == 0.0
    swapped = truth.flip(0)
    assert abs(per_output_misallocated(swapped, truth) - 1.0) < 1e-12
    negative = -torch.ones(2, 2, dtype=torch.float64)  # nothing positive: paid equally, half wrong
    assert abs(per_output_misallocated(negative, truth) - 0.5) < 1e-12
    assert torch.isnan(column_shares(negative)).all()


if __name__ == "__main__":
    test_recovery_and_ties()
    test_per_output_misallocated()
    print("checks tests passed")
