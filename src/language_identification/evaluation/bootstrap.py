"""Paired, class-stratified bootstrap for fixed-label accuracy and macro-F1."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from language_identification.evaluation.comparison import PairedPrediction


def paired_bootstrap(rows: Sequence[PairedPrediction], num_classes: int, scope: str,
                     *, replicates: int = 2000) -> dict:
    """Return percentage-point differences and linear percentile intervals.

    Classes are visited in fixed ID order inside each replicate. Sampling uses
    the same indices for both models and preserves each observed class count.
    """
    if scope not in ("official", "non_overlap") or type(replicates) is not int or replicates < 1:
        raise ValueError("Invalid bootstrap scope or replicate count.")
    if type(num_classes) is not int or num_classes < 1 or not rows:
        raise ValueError("A positive class count and nonempty pairs are required.")
    triples = [(r.true_label_id, r.transformer_label_id, r.fasttext_label_id) for r in rows]
    if any(type(x) is not int or not 0 <= x < num_classes for triple in triples for x in triple):
        raise ValueError("Bootstrap label IDs must be within the fixed class range.")
    true, a, b = np.asarray(triples, dtype=np.int64).T
    groups = [np.flatnonzero(true == i) for i in range(num_classes)]
    groups = [g for g in groups if len(g)]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026, 0 if scope == "official" else 1])))
    support = np.bincount(true, minlength=num_classes)

    def scores(t: np.ndarray, p: np.ndarray) -> tuple[float, float]:
        correct = t == p
        tp = np.bincount(t[correct], minlength=num_classes)
        predicted = np.bincount(p, minlength=num_classes)
        denominator = support + predicted
        f1 = np.divide(2 * tp, denominator, out=np.zeros(num_classes, dtype=float), where=denominator != 0)
        return float(correct.mean()), float(f1.mean())

    differences = np.empty((replicates, 2), dtype=np.float64)
    for i in range(replicates):
        indices = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        sa, sb = scores(true[indices], a[indices]), scores(true[indices], b[indices])
        differences[i] = (np.asarray(sa) - np.asarray(sb)) * 100
    bounds = np.quantile(differences, [0.025, 0.975], axis=0, method="linear")
    sa, sb = scores(true, a), scores(true, b)
    return {
        "scope": scope, "replicates": replicates, "seed_sequence": [2026, 0 if scope == "official" else 1],
        "generator": "PCG64", "numpy_version": np.__version__, "quantile_method": "linear",
        "metrics": {name: {"transformer": sa[i], "fasttext": sb[i],
                            "difference_pp": (sa[i] - sb[i]) * 100,
                            "lower_pp": float(bounds[0, i]), "upper_pp": float(bounds[1, i])}
                    for i, name in enumerate(("accuracy", "macro_f1"))},
        "differences_pp": differences.tolist(),
    }
