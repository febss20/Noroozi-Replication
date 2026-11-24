"""Uji statistik untuk membandingkan dua model (M8).

Pilihan uji mengikuti Rainio, Teuho, dan Klén (2024), Scientific Reports 14:6086:
McNemar untuk prediksi pada set uji yang sama, DeLong untuk ROC AUC, Wilcoxon
signed-rank untuk nilai metrik berpasangan, dan Friedman untuk banyak model.
Mereka juga mengingatkan bahwa nilai dari resampling tidak independen, sehingga
p-value Wilcoxon atas seed CV perlu dibaca hati-hati.
5x2 CV paired t-test mengikuti Dietterich (1998), Neural Computation 10(7).
"""

from __future__ import annotations

import numpy as np
from scipy import stats as st


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """McNemar eksak (binomial) atas pasangan benar/salah dua model pada instance yang sama."""
    from statsmodels.stats.contingency_tables import mcnemar

    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())   # A benar, B salah
    n10 = int((~a & b).sum())   # A salah, B benar
    table = [[int((a & b).sum()), n01], [n10, int((~a & ~b).sum())]]
    res = mcnemar(table, exact=True)
    return {"n": int(len(a)), "a_benar_b_salah": n01, "a_salah_b_benar": n10,
            "statistic": float(res.statistic), "p": float(res.pvalue)}


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict:
    """Uji DeLong untuk selisih dua ROC AUC berkorelasi (DeLong dkk., 1988).

    Implementasi memakai komponen struktural dengan midrank (Sun dan Xu, 2014).
    """
    y = np.asarray(y, int)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v10, v01 = [], [], []
    for s in (np.asarray(score_a, float), np.asarray(score_b, float)):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(s)
        auc = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[pos] - tx) / n)
        v01.append(1 - (tz[neg] - ty) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    cov = s10 / m + s01 / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    if var <= 0:
        return {"auc_a": aucs[0], "auc_b": aucs[1], "z": 0.0, "p": 1.0}
    z = diff / np.sqrt(var)
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z), "p": float(2 * st.norm.sf(abs(z)))}


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon signed-rank dua sisi. Selisih nol dibuang (zero_method='wilcox')."""
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = int((np.abs(d) > 1e-12).sum())
    if nz == 0:
        return {"n": len(d), "n_bukan_nol": 0, "statistic": float("nan"), "p": 1.0, "selisih_mean": 0.0}
    res = st.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return {"n": len(d), "n_bukan_nol": nz, "statistic": float(res.statistic), "p": float(res.pvalue),
            "selisih_mean": float(d.mean())}


def paired_ttest_5x2cv(diffs: np.ndarray) -> dict:
    """5x2 CV paired t-test (Dietterich, 1998).

    diffs: array 5 x 2, selisih error (atau metrik) model A - B pada fold j ulangan i.
    t = p_1^(1) / sqrt(mean_i s_i^2), dengan s_i^2 = (p_i1 - pbar_i)^2 + (p_i2 - pbar_i)^2, df = 5.
    """
    d = np.asarray(diffs, float)
    assert d.shape == (5, 2)
    pbar = d.mean(axis=1)
    s2 = ((d - pbar[:, None]) ** 2).sum(axis=1)
    denom = np.sqrt(s2.mean())
    t = d[0, 0] / denom if denom > 0 else 0.0
    return {"t": float(t), "df": 5, "p": float(2 * st.t.sf(abs(t), df=5)), "selisih_mean": float(d.mean())}


def holm(pvalues: list[float]) -> list[float]:
    from statsmodels.stats.multitest import multipletests

    return list(multipletests(pvalues, method="holm")[1])


def friedman(matrix: np.ndarray) -> dict:
    """Friedman atas matriks seed x model."""
    res = st.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
    return {"statistic": float(res.statistic), "p": float(res.pvalue), "n_seed": matrix.shape[0],
            "n_model": matrix.shape[1]}
