"""The hand-written K-best and RFE must select the same features as scikit-learn."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine
from sklearn.feature_selection import RFE, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from solutions.feature_selection import anova_f_scores, k_best, rfe

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def wine():
    data = load_wine(as_frame=True)
    _, _, y, _ = train_test_split(
        data.data, data.target, test_size=0.3, stratify=data.target, random_state=42
    )
    X = pd.read_csv(ROOT / "data/wine/X_train.csv")
    return pd.DataFrame(MinMaxScaler().fit_transform(X), columns=X.columns), y


def test_f_scores_equal_sklearn(wine):
    X, y = wine
    np.testing.assert_allclose(anova_f_scores(X, y), f_classif(X, y)[0])


@pytest.mark.parametrize("k", range(1, 14))
def test_k_best_equals_sklearn(wine, k):
    X, y = wine
    expected = X.columns[SelectKBest(f_classif, k=k).fit(X, y).get_support()]
    assert k_best(X, y, k) == list(expected)


def test_k_best_accepts_another_score(wine):
    X, y = wine

    def score(X, y):
        return mutual_info_classif(X, y, random_state=0)

    expected = X.columns[SelectKBest(score, k=5).fit(X, y).get_support()]
    assert k_best(X, y, 5, score) == list(expected)


@pytest.mark.parametrize("n", [1, 4, 8, 13])
def test_rfe_equals_sklearn(wine, n):
    X, y = wine
    model = LogisticRegression()
    expected = X.columns[RFE(model, n_features_to_select=n).fit(X, y).get_support()]
    assert rfe(model, X, y, n) == list(expected)


def test_rfe_binary_target_and_fitted_estimator_untouched(wine):
    X, y = wine
    binary, model = (y == 0).astype(int), LogisticRegression()
    expected = X.columns[RFE(model, n_features_to_select=3).fit(X, binary).get_support()]
    assert rfe(model, X, binary, 3) == list(expected)
    assert not hasattr(model, "coef_")


@pytest.mark.parametrize("count", [0, 14, -1])
def test_wrong_number_of_features(wine, count):
    X, y = wine
    with pytest.raises(ValueError, match="from 1 to 13"):
        k_best(X, y, count)
    with pytest.raises(ValueError, match="from 1 to 13"):
        rfe(LogisticRegression(), X, y, count)


def test_readme_table_equals_results_file():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for row in pd.read_csv(ROOT / "results.csv").itertuples():
        line = f"| {row.method} | {row.features} | {row.cv_f1:.3f} | {row.test_f1:.3f} |"
        assert line in readme


@pytest.mark.parametrize("path", ["main.ipynb", "homework/hw1.ipynb", "homework/hw2.ipynb"])
def test_notebooks_have_no_errors_or_local_paths(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    outputs = [o for c in json.loads(text)["cells"] for o in c.get("outputs", [])]
    assert outputs, "the notebook is stored with its outputs"
    assert not [o for o in outputs if o["output_type"] == "error" or o.get("name") == "stderr"]
    assert not re.search(r"[A-Za-z]:\\\\|/home/|/Users/", text)
