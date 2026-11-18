"""Metrics and statistics agree with scikit-learn / known values."""
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from triage.metrics import ClusterBootstrap, encode, holm, macro_f1, mcnemar_exact, scores


def test_scores_match_sklearn_with_invalid_predictions():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    p = rng.integers(0, 4, 200)                     # 3 = invalid output
    s = scores(y, p)
    ref = f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)
    assert abs(s["macro_f1"] - ref) < 1e-12
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    assert abs(s["bug_precision"] - pr[0]) < 1e-12 and abs(s["question_recall"] - rc[2]) < 1e-12
    assert abs(s["accuracy"] - np.mean(y == p)) < 1e-12


def test_encode_maps_missing_and_unknown_to_invalid():
    assert encode(["bug", "feature", "question", None, "enhancement"]).tolist() == [0, 1, 2, 3, 3]


def test_constant_bug_baseline_values():
    y = np.repeat([0, 1, 2], 100)
    s = scores(y, np.zeros(300, int))
    assert abs(s["accuracy"] - 1 / 3) < 1e-12 and abs(s["macro_f1"] - 1 / 6) < 1e-12


def test_weights_equal_duplication():
    y, p = np.array([0, 1, 2, 2]), np.array([0, 2, 2, 1])
    w = np.array([2, 1, 3, 1.0])
    yy, pp = np.repeat(y, [2, 1, 3, 1]), np.repeat(p, [2, 1, 3, 1])
    assert abs(macro_f1(y, p, w) - macro_f1(yy, pp)) < 1e-12


def test_mcnemar_and_holm():
    a = np.array([True] * 10 + [False] * 2 + [True] * 5)
    b = np.array([False] * 10 + [True] * 2 + [True] * 5)
    r = mcnemar_exact(a, b)
    assert r["a_only_correct"] == 10 and r["b_only_correct"] == 2
    assert abs(r["p_value"] - 0.0385742) < 1e-6
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_bootstrap_is_reproducible_and_zero_for_identical_methods():
    keys = [f"k{i}" for i in range(60)] + ["k0"]               # one duplicate text cluster
    strata = [f"r|{i % 3}" for i in range(60)] + ["r|0"]
    y = np.array([i % 3 for i in range(61)])
    p = (y + (np.arange(61) % 5 == 0)) % 3
    b1 = ClusterBootstrap(keys, strata, n_resamples=200, seed=1)
    b2 = ClusterBootstrap(keys, strata, n_resamples=200, seed=1)
    stat = lambda w: macro_f1(y, p, w) - macro_f1(y, p, w)
    assert b1.interval(stat) == (0.0, 0.0, 0.0)
    s2 = lambda w: macro_f1(y, p, w)
    assert b1.interval(s2) == b2.interval(s2)
    assert b1.n_clusters == 60
