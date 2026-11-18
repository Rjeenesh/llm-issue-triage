"""Metric and statistics functions (weighted, so the bootstrap can reuse them).

Label coding: bug=0, feature=1, question=2, invalid/missing prediction=3. An invalid output is
an incorrect prediction: it counts as a false negative for its reference class and never as a
false positive for a real class. Zero division gives 0 (scikit-learn zero_division=0).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

from .common import LABELS

INDEX = {lab: i for i, lab in enumerate(LABELS)}
INVALID = len(LABELS)


def encode(values) -> np.ndarray:
    return np.array([INDEX.get(v, INVALID) if isinstance(v, str) else INVALID for v in values], dtype=int)


def confusion(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """3 reference rows x 4 prediction columns (bug, feature, question, invalid)."""
    w = np.ones(len(y)) if w is None else w
    m = np.zeros((len(LABELS), len(LABELS) + 1))
    np.add.at(m, (y, p), w)
    return m


def scores(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict:
    cm = confusion(y, p, w)
    tp = np.diag(cm[:, : len(LABELS)])
    pred_tot = cm[:, : len(LABELS)].sum(axis=0)
    ref_tot = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred_tot > 0, tp / pred_tot, 0.0)
        rec = np.where(ref_tot > 0, tp / ref_tot, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    n = cm.sum()
    out = {"n": float(n), "accuracy": float(tp.sum() / n) if n else 0.0, "macro_f1": float(f1.mean())}
    for i, lab in enumerate(LABELS):
        out[f"{lab}_precision"], out[f"{lab}_recall"], out[f"{lab}_f1"] = float(prec[i]), float(rec[i]), float(f1[i])
    return out


def macro_f1(y, p, w=None) -> float:
    return scores(y, p, w)["macro_f1"]


def accuracy(y, p, w=None) -> float:
    w = np.ones(len(y)) if w is None else w
    s = w.sum()
    return float((w * (y == p)).sum() / s) if s else 0.0


class ClusterBootstrap:
    """Paired bootstrap that resamples whole clusters of identical issue text, stratified by
    repository x reference class (D2 section 19). Every prediction of an issue (all strategies,
    all trials) travels with its cluster, preserving the pairing."""

    def __init__(self, text_keys, strata, n_resamples: int = 2000, seed: int = 2026):
        keys = list(text_keys)
        uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
        self.cluster_of_row = np.array([uniq[k] for k in keys])
        n_clusters = len(uniq)
        cluster_stratum = {}
        for row, c in enumerate(self.cluster_of_row):
            cluster_stratum.setdefault(c, strata[row])
        self.strata = {}
        for c in range(n_clusters):
            self.strata.setdefault(cluster_stratum[c], []).append(c)
        self.strata = {s: np.array(cs) for s, cs in self.strata.items()}
        self.n_clusters = n_clusters
        self.n_resamples = n_resamples
        self.seed = seed

    def weights(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_resamples):
            cw = np.zeros(self.n_clusters)
            for cs in self.strata.values():
                draws = rng.integers(len(cs), size=len(cs))
                np.add.at(cw, cs[draws], 1.0)
            yield cw[self.cluster_of_row]

    def interval(self, statistic) -> tuple[float, float, float]:
        """statistic(w) -> float. Returns (observed, 2.5th percentile, 97.5th percentile)."""
        observed = statistic(np.ones(len(self.cluster_of_row)))
        dist = np.array([statistic(w) for w in self.weights()])
        dist = dist[~np.isnan(dist)]
        if len(dist) == 0:
            return observed, float("nan"), float("nan")
        return observed, float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on paired binary correctness. b = A right & B wrong, c = A wrong & B right."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    odds = (b + 0.5) / (c + 0.5)
    return {"n_pairs": int(len(correct_a)), "a_only_correct": b, "b_only_correct": c,
            "p_value": float(p), "discordant_odds_ratio_a_vs_b": round(odds, 4)}


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()
