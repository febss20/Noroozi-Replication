"""Tes modul statistik M8 terhadap implementasi rujukan."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hdrep.stats import delong_test, mcnemar_exact, paired_ttest_5x2cv, wilcoxon_paired  # noqa: E402


def test_mcnemar_counts_and_identity():
    a = np.array([1, 1, 0, 0, 1, 1, 1, 0], bool)
    b = np.array([1, 0, 1, 0, 1, 0, 1, 0], bool)
    r = mcnemar_exact(a, b)
    assert (r["a_benar_b_salah"], r["a_salah_b_benar"]) == (2, 1)
    assert mcnemar_exact(a, a)["p"] == 1.0


def test_delong_auc_matches_sklearn_and_identity():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s1 = y + rng.normal(0, 1, 200)
    s2 = y + rng.normal(0, 1.5, 200)
    r = delong_test(y, s1, s2)
    assert abs(r["auc_a"] - roc_auc_score(y, s1)) < 1e-12
    assert abs(r["auc_b"] - roc_auc_score(y, s2)) < 1e-12
    assert delong_test(y, s1, s1)["p"] == 1.0


def test_5x2cv_formula():
    d = np.array([[0.02, 0.04], [0.01, 0.03], [0.0, 0.02], [0.03, 0.01], [0.02, 0.0]])
    s2 = sum((r[0] - r.mean()) ** 2 + (r[1] - r.mean()) ** 2 for r in d)
    expected_t = 0.02 / np.sqrt(s2 / 5)
    assert abs(paired_ttest_5x2cv(d)["t"] - expected_t) < 1e-12


def test_wilcoxon_all_zero():
    assert wilcoxon_paired(np.ones(5), np.ones(5))["p"] == 1.0
