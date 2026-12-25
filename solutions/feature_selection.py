"""Solutions to homework 1: K-best and recursive feature elimination by hand."""

import numpy as np
import pandas as pd
from sklearn.base import clone


def anova_f_scores(X: pd.DataFrame, y) -> pd.Series:
    """F statistic per feature: spread between the class means over spread inside the classes."""
    y = np.asarray(y)
    groups = [X[y == label] for label in np.unique(y)]
    between = sum(len(g) * (g.mean() - X.mean()) ** 2 for g in groups) / (len(groups) - 1)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups) / (len(X) - len(groups))
    return between / within


def k_best(X: pd.DataFrame, y, k: int, score_func=anova_f_scores) -> list[str]:
    """Names of the k features with the highest score, in the column order of X."""
    _check_count(k, X)
    scores = pd.Series(np.asarray(score_func(X, y)), index=X.columns)
    best = set(scores.sort_values(ascending=False, kind="stable").index[:k])
    return [name for name in X.columns if name in best]


def rfe(estimator, X: pd.DataFrame, y, n_features: int) -> list[str]:
    """Fit, drop the feature with the smallest coefficients, repeat until n_features are left."""
    _check_count(n_features, X)
    selected = list(X.columns)
    while len(selected) > n_features:
        model = clone(estimator).fit(X[selected], y)
        # one row of coefficients per class, so add them up over the classes
        importance = (np.atleast_2d(model.coef_) ** 2).sum(axis=0)
        selected.pop(int(importance.argmin()))
    return selected


def _check_count(count: int, X: pd.DataFrame) -> None:
    if not 1 <= count <= X.shape[1]:
        raise ValueError(f"the number of features must be from 1 to {X.shape[1]}, got {count}")
