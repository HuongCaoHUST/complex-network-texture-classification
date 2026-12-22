from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict


def make_lda(**kwargs) -> LinearDiscriminantAnalysis:
    """Create the LDA classifier used in the experiments."""
    kwargs.setdefault("solver", "svd")
    return LinearDiscriminantAnalysis(**kwargs)


def loo_predict(X, y, n_jobs: int = -1, **lda_kwargs) -> np.ndarray:
    """Return Leave-One-Out cross-validated predictions using LDA."""
    clf = make_lda(**lda_kwargs)
    return cross_val_predict(clf, X, y, cv=LeaveOneOut(), n_jobs=n_jobs)


def evaluate_lda(
    X,
    y,
    labels=None,
    n_jobs: int = -1,
    **lda_kwargs,
) -> dict:
    """Evaluate LDA with Leave-One-Out cross-validation.

    Returns
    -------
    dict
        Keys: ``accuracy`` (fraction in [0, 1]), ``y_pred``, ``y_true``,
        ``labels`` and ``confusion_matrix``.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    y_pred = loo_predict(X, y, n_jobs=n_jobs, **lda_kwargs)
    if labels is None:
        labels = sorted(np.unique(y))

    return {
        "accuracy": accuracy_score(y, y_pred),
        "y_pred": y_pred,
        "y_true": y,
        "labels": labels,
        "confusion_matrix": confusion_matrix(y, y_pred, labels=labels),
    }
