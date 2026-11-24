"""Tujuh metrik paper ([P] Tabel 3, hal. 8) dihitung dari weka Evaluation.

Paper tidak menyebut apakah metrik dihitung untuk kelas sakit atau sebagai
weighted average (ASUMSI A10), sehingga keduanya dihitung. Semua nilai dalam persen.
"""

from __future__ import annotations

METRICS = ["accuracy", "precision", "sensitivity", "specificity", "f_measure", "roc_area", "prc_area"]


def from_evaluation(evl, positive_index: int) -> dict[str, float]:
    """Metrik untuk kelas positif (sakit) dan weighted average."""
    pos = {
        "accuracy": evl.percent_correct,
        "precision": 100 * evl.precision(positive_index),
        "sensitivity": 100 * evl.recall(positive_index),
        "specificity": 100 * evl.true_negative_rate(positive_index),
        "f_measure": 100 * evl.f_measure(positive_index),
        "roc_area": 100 * evl.area_under_roc(positive_index),
        "prc_area": 100 * evl.area_under_prc(positive_index),
    }
    weighted = {
        "accuracy": evl.percent_correct,
        "precision": 100 * evl.weighted_precision,
        "sensitivity": 100 * evl.weighted_recall,
        "specificity": 100 * evl.weighted_true_negative_rate,
        "f_measure": 100 * evl.weighted_f_measure,
        "roc_area": 100 * evl.weighted_area_under_roc,
        "prc_area": 100 * evl.weighted_area_under_prc,
    }
    return {"positive": pos, "weighted": weighted}
