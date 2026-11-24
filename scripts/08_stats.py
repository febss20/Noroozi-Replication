"""M8 langkah 2: uji statistik untuk tujuh klaim Tabel 6 paper.

Setiap klaim dibandingkan dengan classifier yang sama tanpa FS, pada dua versi:
  P0  subset paper (Tabel 4) dengan protokol paper (FS pada seluruh data)
  P1  FS di dalam fold (konfigurasi utama replikasi)

Uji:
  Wilcoxon signed-rank   nilai metrik per seed (P0: 10 seed, P1: 10 seed, wrapper NN 3 seed)
  McNemar eksak          prediksi seed 1. Akurasi (semua pasien), sensitivity (pasien sakit),
                         specificity (pasien sehat). Tidak berlaku untuk precision, F-measure, PRC.
  DeLong                 ROC area, probabilitas seed 1
  5x2 CV paired t-test   dari scripts/08a_5x2cv.py
Koreksi Holm diterapkan per jenis uji atas semua baris klaim x versi.
Ditambah Friedman atas semua metode FS untuk SVM (akurasi) dan post-hoc Wilcoxon + Holm.

Keluaran:
  results/tables/m8_claim_tests.csv
  results/tables/m8_friedman.csv
  results/tables/m8_posthoc_svm.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT  # noqa: E402
from hdrep.stats import delong_test, friedman, holm, mcnemar_exact, paired_ttest_5x2cv, wilcoxon_paired  # noqa: E402

TABLES = ROOT / "results" / "tables"
PRED = ROOT / "results" / "predictions"
CLAIMS = [
    ("accuracy", "SVM", "CFS"), ("accuracy", "SVM", "InfoGain"),
    ("sensitivity", "MLP", "GA"), ("specificity", "SVM", "NB"),
    ("precision", "SVM", "CFS"), ("f_measure", "SVM", "CFS"),
    ("roc_area", "BayesNet", "LogisticRegression"), ("prc_area", "BayesNet", "NN"),
]
PAPER = {"accuracy": (83.2, 85.5), "sensitivity": (81, 82.5), "specificity": (89.4, 91.2), "precision": (86, 87.9),
         "f_measure": (81.3, 83.5), "roc_area": (90.3, 90.7), "prc_area": (90, 90.2)}


def per_seed() -> dict[str, pd.DataFrame]:
    p0 = pd.read_csv(TABLES / "m6_runs_paper.csv")
    p1 = pd.concat([pd.read_csv(f) for f in sorted((TABLES / "p1").glob("m7_*_metrics.csv"))]).rename(
        columns={"repeat": "seed"})
    return {"P0": p0[p0.averaging == "positive"], "P1": p1[p1.averaging == "positive"]}


def seed1_predictions() -> dict[str, pd.DataFrame]:
    p0 = pd.read_csv(PRED / "m6_seed1_paper.csv")
    p1 = pd.concat([pd.read_csv(PRED / "m7_utama_r1.csv"), pd.read_csv(PRED / "m7_nn_r1.csv")])
    return {"P0": p0, "P1": p1}


def preds_for(df: pd.DataFrame, method: str, clf: str) -> pd.DataFrame:
    return df[(df.method == method) & (df.classifier == clf)].sort_values("row").reset_index(drop=True)


def main() -> int:
    seeds, preds = per_seed(), seed1_predictions()
    folds = pd.read_csv(TABLES / "m8_5x2cv_folds.csv")
    version_map = {"P0": "subset_paper", "P1": "fs_dalam_fold"}
    rows = []
    for metric, clf, method in CLAIMS:
        for proto in ("P0", "P1"):
            s = seeds[proto]
            a = s[(s.method == method) & (s.classifier == clf)].set_index("seed")[metric]
            b = s[(s.method == "Tanpa FS") & (s.classifier == clf)].set_index("seed")[metric].loc[a.index]
            row = {"metrik": metric, "classifier": clf, "metode_fs": method, "protokol": proto,
                   "paper_sebelum": PAPER[metric][0], "paper_sesudah": PAPER[metric][1],
                   "mean_fs": a.mean(), "mean_tanpa_fs": b.mean()}
            w = wilcoxon_paired(a.to_numpy(), b.to_numpy())
            row.update({"wilcoxon_n_seed": w["n"], "wilcoxon_bukan_nol": w["n_bukan_nol"],
                        "wilcoxon_selisih_mean": w["selisih_mean"], "wilcoxon_p": w["p"]})

            pa, pb = preds_for(preds[proto], method, clf), preds_for(preds[proto], "Tanpa FS", clf)
            assert (pa.row.to_numpy() == pb.row.to_numpy()).all() and len(pa) == 297
            ca, cb = pa.predicted == pa.actual, pb.predicted == pb.actual
            mask = {"accuracy": np.ones(len(pa), bool), "sensitivity": (pa.actual == 1).to_numpy(),
                    "specificity": (pa.actual == 0).to_numpy()}.get(metric)
            if mask is not None:
                mc = mcnemar_exact(ca.to_numpy()[mask], cb.to_numpy()[mask])
                row.update({"mcnemar_n": mc["n"], "mcnemar_fs_benar_tanpa_salah": mc["a_benar_b_salah"],
                            "mcnemar_fs_salah_tanpa_benar": mc["a_salah_b_benar"], "mcnemar_p": mc["p"]})
            if metric == "roc_area":
                dl = delong_test(pa.actual.to_numpy(), pa.prob_sakit.to_numpy(), pb.prob_sakit.to_numpy())
                row.update({"delong_auc_fs": dl["auc_a"], "delong_auc_tanpa_fs": dl["auc_b"], "delong_p": dl["p"]})

            f = folds[(folds.metrik == metric) & (folds.metode_fs == method) & (folds.versi == version_map[proto])]
            if len(f) == 10:
                d = f.sort_values(["ulangan", "fold"]).selisih.to_numpy().reshape(5, 2)
                t = paired_ttest_5x2cv(d)
                row.update({"5x2cv_selisih_mean": t["selisih_mean"], "5x2cv_t": t["t"], "5x2cv_p": t["p"]})
            rows.append(row)
    res = pd.DataFrame(rows)
    for test in ("wilcoxon", "mcnemar", "delong", "5x2cv"):
        col = f"{test}_p"
        mask = res[col].notna()
        res.loc[mask, f"{test}_p_holm"] = holm(res.loc[mask, col].tolist())
    res.to_csv(TABLES / "m8_claim_tests.csv", index=False)

    fr_rows, post_rows = [], []
    for proto in ("P0", "P1"):
        s = seeds[proto]
        svm = s[(s.classifier == "SVM") & (s.method != "NN")].pivot(index="seed", columns="method", values="accuracy")
        fr = friedman(svm.to_numpy())
        fr_rows.append({"protokol": proto, **fr, "metode": " ".join(svm.columns)})
        tests = []
        for method in svm.columns:
            if method == "Tanpa FS":
                continue
            w = wilcoxon_paired(svm[method].to_numpy(), svm["Tanpa FS"].to_numpy())
            tests.append({"protokol": proto, "metode": method, "selisih_mean": w["selisih_mean"],
                          "bukan_nol": w["n_bukan_nol"], "p": w["p"]})
        ph = holm([t["p"] for t in tests])
        for t, p in zip(tests, ph):
            t["p_holm"] = p
        post_rows += tests
    pd.DataFrame(fr_rows).to_csv(TABLES / "m8_friedman.csv", index=False)
    pd.DataFrame(post_rows).to_csv(TABLES / "m8_posthoc_svm.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    cols = ["metrik", "classifier", "metode_fs", "protokol", "mean_fs", "mean_tanpa_fs", "wilcoxon_p",
            "wilcoxon_p_holm", "mcnemar_fs_benar_tanpa_salah", "mcnemar_fs_salah_tanpa_benar", "mcnemar_p",
            "mcnemar_p_holm", "delong_p", "5x2cv_selisih_mean", "5x2cv_p", "5x2cv_p_holm"]
    print(res[cols].round(4).to_string(index=False))
    print(pd.DataFrame(fr_rows).drop(columns="metode").round(4).to_string(index=False))
    print(pd.DataFrame(post_rows).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
