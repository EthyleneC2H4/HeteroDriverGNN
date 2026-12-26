import numpy as np
from scipy.sparse import csr_matrix
import pytest
from auditlib import (
    thirds,
    graph,
    training_neighbours,
    shuffled_nodes,
    replace_gate,
    paired,
    paired_grid,
    checked_scores,
)


def test_group_weights_preserve_classes_and_ties():
    y = np.repeat([0, 1], 7)
    h = np.array([0, 0, 0, 0.3, 0.7, 0.8, 0.9, 0.1, 0.1, 0.2, 0.5, 1.0, 1.0, 1.0])
    lo, hi = thirds(y, h, np.ones(14, dtype=bool))
    for c in (lo, hi):
        assert c.min() >= 0 and c.max() <= 1
        np.testing.assert_allclose([c[y == 0].sum(), c[y == 1].sum()], [7 / 3] * 2)
    np.testing.assert_allclose(lo[:3], [7 / 9] * 3)
    assert np.all(hi[-3:] > 0) and not np.any(hi[:3])
    lo, hi = thirds(y, np.zeros(14), np.ones(14, dtype=bool))
    np.testing.assert_allclose(lo, hi)


def test_unique_training_neighbours_only():
    # input copies of 0 and 1 in a second network, plus self and held-out edges
    g = graph(np.array([[1, 2, 3, 0, 5], [0, 0, 0, 0, 4]]), np.array([0, 1, 2, 3, 0, 1]), 4)
    assert g.nnz == 3
    count, rate = training_neighbours(g, [0, 3], [1, 2], np.array([1, 0, 1, 0]))
    assert count.tolist() == [2, 0] and rate[0] == 0.5 and np.isnan(rate[1])
    with pytest.raises(ValueError):
        training_neighbours(g, [0], [0, 1], np.array([0, 1, 0, 1]))


def test_permutation_and_interventions():
    import torch

    b = np.repeat([0, 1], 12)
    d = np.tile(np.repeat([0, 1, 3, 4], 3), 2)
    p = shuffled_nodes(b, d, 7001)
    assert np.array_equal(np.sort(p), np.arange(len(d))) and not np.array_equal(
        p, np.arange(len(d))
    )
    assert (b[p] == b).all() and (d[p] == d).all()
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.3, 0.2]])
    b = torch.tensor([0, 0, 1])
    assert torch.allclose(
        replace_gate(a, b, "mean"), torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.3, 0.2]])
    )
    assert torch.allclose(replace_gate(a, b, "shuffle", torch.tensor([1, 0, 2])), a[[1, 0, 2]])
    assert torch.allclose(replace_gate(a, b, "smooth"), torch.ones_like(a))


def test_corrected_pairs_and_validation():
    x = np.arange(10.0)
    ans = paired(x)
    assert ans["delta"] == 4.5 and np.isclose(ans["se"], np.sqrt(0.35 * np.var(x, ddof=1)))
    with pytest.raises(ValueError):
        paired(x[:9])
    with pytest.raises(ValueError):
        paired_grid([(1, 1, 1, 1.0)] * 30)
    with pytest.raises(ValueError):
        checked_scores([0.2, 0.5], [0.2, 0.4])


def test_scoring_direction_and_class_balance():
    from summary import metric, gain

    y = np.array([0, 0, 0, 1])
    good = np.array([0.0, 0.0, 0.0, 1.0])
    bad = np.array([1.0, 1.0, 1.0, 0.5])

    def score(pred):
        return metric(y, pred, np.ones(4))

    assert np.isclose(score(good)[0], 1)
    assert np.isclose(score(bad)[1], 0.625)
    assert np.allclose(gain(score(good), score(bad)), [0.75, 0.625])


def test_holm_and_grid_dependence():
    from auditlib import holm, folds, seeds

    assert np.allclose(holm([0.05, 0.04, 0.001]), [0.08, 0.08, 0.003])
    a = paired_grid(
        [
            (r, f, s, (r - 1) * 5 + f - 1 + {1: 0.1, 2: -0.1, 72: 0}[s])
            for r, f in folds
            for s in seeds
        ]
    )
    assert np.isclose(a["se"], np.sqrt(0.35 * np.var(np.arange(10.0), ddof=1)))


def test_ties_and_coverage_in_subgroups():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    h = np.array([0, 0.5, 0.9, np.nan, 0.2, 0.8, 0.8, 1.0])
    lo, hi = thirds(y, h, np.isfinite(h))
    assert lo[3] == hi[3] == 0 and np.isclose(hi.sum(), 7 / 3)
    assert np.isclose(lo[0], 1) and np.isclose(hi[2], 1)
