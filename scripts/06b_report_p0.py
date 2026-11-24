"""M6 langkah 2: ringkasan grid P0 dan perbandingan dengan Tabel 6 paper.

Masukan:  results/tables/m6_runs_paper.csv, results/tables/m6_runs_replikasi.csv
Keluaran:
  results/tables/m6_summary.csv          rata-rata, sd, min, max per jalur x metode x classifier
  results/tables/m6_table6_replica.csv   pembanding Tabel 6 (nilai terbaik sebelum dan sesudah FS)
  results/tables/m6_paper_claims.csv     tujuh kombinasi yang diklaim Tabel 6, diuji per seed
  results/tables/m6_best_of_grid.csv     efek memilih kombinasi terbaik dari 112 kombinasi per seed
  results/tables/m6_fs_effect.csv        jumlah metode FS yang menaikkan/menurunkan tiap classifier
  results/figures/m6_delta_<metrik>_<jalur>.png   heatmap selisih terhadap baseline
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT  # noqa: E402
from hdrep.metrics import METRICS  # noqa: E402

TABLES, FIGS = ROOT / "results" / "tables", ROOT / "results" / "figures"
AVG = "positive"   # ASUMSI A10, konsisten dengan M2

# FAKTA Tabel 6 paper ([P] hal. 11)
PAPER_T6 = {
    "accuracy": (83.2, "SVM, BayesNet", 85.5, [("SVM", m) for m in ("CFS", "InfoGain", "SymmetricalUncertainty")]),
    "sensitivity": (81.0, "MLP", 82.5, [("MLP", "GA")]),
    "specificity": (89.4, "SVM", 91.2, [("SVM", "NB")]),
    "precision": (86.0, "SVM", 87.9, [("SVM", m) for m in ("CFS", "InfoGain", "SymmetricalUncertainty")]),
    "f_measure": (81.3, "BayesNet", 83.5, [("SVM", m) for m in ("CFS", "InfoGain", "SymmetricalUncertainty")]),
    "roc_area": (90.3, "BayesNet", 90.7, [("BayesNet", "LogisticRegression")]),
    "prc_area": (90.0, "BayesNet", 90.2, [("BayesNet", "NN")]),
}
METHOD_ORDER = ["CFS", "InfoGain", "GainRatio", "Relief", "SymmetricalUncertainty", "Forward", "Backward",
                "SVM", "NB", "LogisticRegression", "NN", "KNN", "DecisionTree", "GA", "PSO", "ABC"]
CLF_ORDER = ["BayesNet", "NaiveBayes", "MLP", "SVM", "LogitBoost", "J48", "RandomForest"]


def load() -> pd.DataFrame:
    runs = pd.concat([pd.read_csv(TABLES / f"m6_runs_{t}.csv") for t in ("paper", "replikasi")])
    return runs[runs.averaging == AVG]


def summary(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["track", "group", "method", "n_features", "classifier"])[METRICS]
    out = g.agg(["mean", "std", "min", "max"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    seed1 = runs[runs.seed == 1].set_index(["track", "group", "method", "n_features", "classifier"])[METRICS]
    seed1.columns = [f"{m}_seed1" for m in METRICS]
    return out.join(seed1).reset_index()


def table6(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, (p_before, p_before_m, p_after, p_after_combos) in PAPER_T6.items():
        row = {"metrik": metric, "paper_sebelum": p_before, "paper_model_sebelum": p_before_m,
               "paper_sesudah": p_after, "paper_kombinasi_sesudah": " / ".join(f"{c}+{m}" for c, m in p_after_combos),
               "paper_selisih": round(p_after - p_before, 1)}
        for track in ("paper", "replikasi"):
            t = runs[runs.track == track]
            base = t[t.method == "Tanpa FS"]
            fs = t[t.method != "Tanpa FS"]
            b1 = base[base.seed == 1].set_index("classifier")[metric]
            f1 = fs[fs.seed == 1].set_index(["classifier", "method"])[metric]
            bm = base.groupby("classifier")[metric].mean()
            fm = fs.groupby(["classifier", "method"])[metric].mean()
            row.update({
                f"{track}_seed1_sebelum": round(b1.max(), 2), f"{track}_seed1_model_sebelum": b1.idxmax(),
                f"{track}_seed1_sesudah": round(f1.max(), 2), f"{track}_seed1_kombinasi_sesudah": "+".join(f1.idxmax()),
                f"{track}_seed1_selisih": round(f1.max() - b1.max(), 2),
                f"{track}_mean_sebelum": round(bm.max(), 2), f"{track}_mean_model_sebelum": bm.idxmax(),
                f"{track}_mean_sesudah": round(fm.max(), 2), f"{track}_mean_kombinasi_sesudah": "+".join(fm.idxmax()),
                f"{track}_mean_selisih": round(fm.max() - bm.max(), 2),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def paper_claims(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, (p_before, _, p_after, combos) in PAPER_T6.items():
        for clf, method in combos:
            for track in ("paper", "replikasi"):
                t = runs[(runs.track == track) & (runs.classifier == clf)]
                combo = t[t.method == method].set_index("seed")[metric]
                base = t[t.method == "Tanpa FS"].set_index("seed")[metric]
                diff = (combo - base).dropna()
                rows.append({
                    "metrik": metric, "classifier": clf, "metode_fs": method, "jalur": track,
                    "paper_nilai": p_after, "replikasi_seed1": round(combo.loc[1], 2),
                    "replikasi_mean": round(combo.mean(), 2), "replikasi_sd": round(combo.std(), 2),
                    "replikasi_min": round(combo.min(), 2), "replikasi_max": round(combo.max(), 2),
                    "baseline_classifier_mean": round(base.mean(), 2),
                    "selisih_vs_baseline_mean": round(diff.mean(), 2),
                    "seed_naik": int((diff > 1e-9).sum()), "seed_turun": int((diff < -1e-9).sum()),
                    "seed_sama": int((diff.abs() <= 1e-9).sum()),
                    "paper_dalam_rentang_10_seed": bool(combo.min() - 1e-9 <= p_after <= combo.max() + 1e-9),
                })
    return pd.DataFrame(rows)


def best_of_grid(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for track in ("paper", "replikasi"):
        t = runs[(runs.track == track) & (runs.method != "Tanpa FS")]
        per_seed = t.groupby("seed").accuracy.max()
        combo_means = t.groupby(["classifier", "method"]).accuracy.mean()
        best_combo = combo_means.idxmax()
        rows.append({
            "jalur": track, "kombinasi": len(combo_means),
            "rata_rata_maksimum_per_seed": round(per_seed.mean(), 2),
            "rentang_maksimum_per_seed": f"{per_seed.min():.2f} sampai {per_seed.max():.2f}",
            "kombinasi_terbaik_rata_rata": "+".join(best_combo), "nilai_kombinasi_terbaik_rata_rata": round(combo_means.max(), 2),
            "rata_rata_semua_kombinasi": round(combo_means.mean(), 2),
        })
    return pd.DataFrame(rows)


def fs_effect(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for track in ("paper", "replikasi"):
        t = runs[runs.track == track]
        means = t.groupby(["classifier", "method"]).accuracy.mean().unstack()
        for clf in CLF_ORDER:
            base = means.loc[clf, "Tanpa FS"]
            d = means.loc[clf, METHOD_ORDER] - base
            rows.append({"jalur": track, "classifier": clf, "baseline_mean": round(base, 2),
                         "metode_naik": int((d > 0.05).sum()), "metode_turun": int((d < -0.05).sum()),
                         "selisih_terbaik": round(d.max(), 2), "metode_terbaik": d.idxmax(),
                         "selisih_terburuk": round(d.min(), 2), "metode_terburuk": d.idxmin()})
    return pd.DataFrame(rows)


def heatmap(runs: pd.DataFrame, metric: str, track: str, label: str) -> Path:
    t = runs[runs.track == track]
    means = t.groupby(["method", "classifier"])[metric].mean().unstack()
    delta = means.loc[METHOD_ORDER, CLF_ORDER] - means.loc["Tanpa FS", CLF_ORDER]
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    lim = max(1.0, float(np.nanmax(np.abs(delta.values))))
    fig, ax = plt.subplots(figsize=(8.4, 7.4), dpi=150)
    im = ax.imshow(delta.values, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim), aspect="auto")
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            v = delta.values[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 * lim else "#0b0b0b")
    ax.set_xticks(range(len(CLF_ORDER)), CLF_ORDER, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(METHOD_ORDER)), METHOD_ORDER, fontsize=9)
    for y in (4.5, 12.5):
        ax.axhline(y, color="white", linewidth=2)
    ax.set_title(f"Selisih {label} terhadap tanpa FS (rata-rata 10 seed, subset {track})", fontsize=10)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("poin persen (biru = naik, merah = turun)", fontsize=8)
    fig.tight_layout()
    out = FIGS / f"m6_delta_{metric}_{track}.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    runs = load()
    summary(runs).round(3).to_csv(TABLES / "m6_summary.csv", index=False)
    t6 = table6(runs)
    t6.to_csv(TABLES / "m6_table6_replica.csv", index=False)
    claims = paper_claims(runs)
    claims.to_csv(TABLES / "m6_paper_claims.csv", index=False)
    bog = best_of_grid(runs)
    bog.to_csv(TABLES / "m6_best_of_grid.csv", index=False)
    eff = fs_effect(runs)
    eff.to_csv(TABLES / "m6_fs_effect.csv", index=False)
    for metric, label in (("accuracy", "akurasi"), ("f_measure", "F-measure"), ("roc_area", "ROC area")):
        for track in ("paper", "replikasi"):
            heatmap(runs, metric, track, label)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t6.to_string(index=False))
    print(claims.to_string(index=False))
    print(bog.to_string(index=False))
    print(eff.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
