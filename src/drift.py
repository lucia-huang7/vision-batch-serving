"""Population Stability Index with fixed validation bins and categorical classes."""

import numpy as np

METRICS = ("brightness", "sharpness", "prediction_confidence", "predicted_class")


def _shares(counts):
    counts = np.asarray(counts, dtype=float)
    if counts.sum() <= 0:
        raise ValueError("empty distribution")
    # Floor zero-probability bins and renormalize both distributions.
    shares = np.maximum(counts / counts.sum(), 1e-4)
    return shares / shares.sum()


def _counts(reference, values):
    if reference["kind"] == "numeric":
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("non-finite observations")
        return np.histogram(values, [-np.inf, *reference["edges"], np.inf])[0]
    labels = {name: index for index, name in enumerate(reference["labels"])}
    counts = np.zeros(len(labels) + 1, dtype=int)
    for value in values:
        counts[labels.get(value, len(labels))] += 1
    return counts


def numeric_reference(values, bins=10):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("reference must contain finite observations")
    edges = np.unique(np.quantile(values, np.arange(1, bins) / bins)).tolist()
    reference = {"kind": "numeric", "edges": edges}
    reference["counts"] = _counts(reference, values).tolist()
    return reference


def categorical_reference(values, labels):
    reference = {"kind": "categorical", "labels": sorted(set(labels))}
    reference["counts"] = _counts(reference, values).tolist()
    return reference


def psi(reference, values):
    expected = _shares(reference["counts"])
    actual = _shares(_counts(reference, values))
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def all_psi(references, rows):
    return {metric: psi(reference, [row[metric] for row in rows])
            for metric, reference in references.items()}
