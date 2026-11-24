"""M7 langkah 2: ringkasan P1 dan selisih terhadap P0.

P0 = feature selection pada seluruh data, lalu 10-fold CV (jalur replikasi M6).
P1 = feature selection di dalam setiap fold latih, fold dan seed sama dengan P0.
Selisih P0 - P1 dihitung berpasangan per seed. Nilai positif = P0 lebih optimis.

Keluaran:
  results/tables/m7_summary.csv           rata-rata dan sd P1 per metode x classifier
  results/tables/m7_p0_vs_p1.csv          selisih berpasangan P0 - P1 untuk 7 metrik
  results/tables/m7_fs_effect_p1.csv      efek FS terhadap tanpa FS di bawah P1
  results/tables/m7_paper_claims_p1.csv   kombinasi Tabel 6 paper di bawah P0 dan P1
  results/tables/m7_best_of_grid.csv      maksimum dari semua kombinasi per seed, P0 vs P1
  results/tables/m7_stability.csv         stabilitas subset antar fold
  results/tables/m7_feature_frequency.csv persentase fold yang memilih tiap fitur
  results/figures/m7_*.png
"""

import itertools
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
from hdrep.data import FEATURES  # noqa: E402
from hdrep.metrics import METRICS  # noqa: E402

TABLES, FIGS = ROOT / "results" / "tables", ROOT / "results" / "figures"
AVG = "positive"
METHOD_ORDER = ["CFS", "InfoGain", "GainRatio", "Relief", "SymmetricalUncertainty", "Forward", "Backward",
                "SVM", "NB", "LogisticRegression", "NN", "KNN", "DecisionTree", "GA", "PSO", "ABC"]
CLF_ORDER = ["BayesNet", "NaiveBayes", "MLP", "SVM", "LogitBoost", "J48", "RandomForest"]
CLAIMS = [("accuracy", "SVM", "CFS"), ("accuracy", "SVM", "InfoGain"), ("accuracy", "SVM", "SymmetricalUncertainty"),
          ("sensitivity", "MLP", "GA"), ("specificity", "SVM", "NB"), ("precision", "SVM", "CFS"),
          ("f_measure", "SVM", "CFS"), ("roc_area", "BayesNet", "LogisticRegression"), ("prc_area", "BayesNet", "NN")]
PAPER_VALUES = {"accuracy": 85.5, "sensitivity": 82.5, "specificity": 91.2, "precision": 87.9, "f_measure": 83.5,
                "roc_area": 90.7, "prc_area": 90.2}
DIV = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])


def load_p1() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = TABLES / "p1"
    metrics = pd.concat([pd.read_csv(f) for f in sorted(d.glob("m7_*_metrics.csv"))])
    sels = pd.concat([pd.read_csv(f) for f in sorted(d.glob("m7_*_selections.csv"))])
    metrics = metrics[metrics.averaging == AVG].rename(columns={"repeat": "seed"})
    return metrics, sels


def load_p0() -> pd.DataFrame:
    p0 = pd.read_csv(TABLES / "m6_runs_replikasi.csv")
    return p0[p0.averaging == AVG]


def paired(p0: pd.DataFrame, p1: pd.DataFrame) -> pd.DataFrame:
    key = ["method", "classifier", "seed"]
    m = p0[key + METRICS].merge(p1[key + METRICS], on=key, suffixes=("_p0", "_p1"))
    rows = []
    for (method, clf), g in m.groupby(["method", "classifier"]):
        row = {"method": method, "classifier": clf, "n_seed": len(g)}
        for met in METRICS:
            d = g[f"{met}_p0"] - g[f"{met}_p1"]
            row.update({f"{met}_p0": g[f"{met}_p0"].mean(), f"{met}_p1": g[f"{met}_p1"].mean(),
                        f"{met}_selisih": d.mean(), f"{met}_selisih_sd": d.std(),
                        f"{met}_seed_p0_lebih_tinggi": int((d > 1e-9).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def fs_effect(p1: pd.DataFrame) -> pd.DataFrame:
    base = p1[p1.method == "Tanpa FS"].set_index(["classifier", "seed"])
    rows = []
    for (method, clf), g in p1[p1.method != "Tanpa FS"].groupby(["method", "classifier"]):
        g = g.set_index(["classifier", "seed"])
        d = g.accuracy - base.loc[g.index, "accuracy"]
        rows.append({"method": method, "classifier": clf, "n_seed": len(g), "accuracy_p1": g.accuracy.mean(),
                     "baseline_p1": base.loc[g.index, "accuracy"].mean(), "selisih": d.mean(), "selisih_sd": d.std(),
                     "seed_naik": int((d > 1e-9).sum()), "seed_turun": int((d < -1e-9).sum())})
    return pd.DataFrame(rows)


def claims(p0: pd.DataFrame, p1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, clf, method in CLAIMS:
        for proto, df in (("P0", p0), ("P1", p1)):
            g = df[(df.classifier == clf) & (df.method == method)].set_index("seed")[metric]
            b = df[(df.classifier == clf) & (df.method == "Tanpa FS")].set_index("seed")[metric].loc[g.index]
            d = g - b
            rows.append({"metrik": metric, "classifier": clf, "metode_fs": method, "protokol": proto,
                         "n_seed": len(g), "paper": PAPER_VALUES[metric], "mean": g.mean(), "sd": g.std(),
                         "min": g.min(), "max": g.max(), "selisih_vs_tanpa_fs": d.mean(),
                         "seed_naik": int((d > 1e-9).sum()), "seed_turun": int((d < -1e-9).sum())})
    return pd.DataFrame(rows)


def best_of_grid(p0: pd.DataFrame, p1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    seeds = sorted(set(p1.seed))
    for proto, df in (("P0", p0), ("P1", p1)):
        t = df[(df.method != "Tanpa FS") & (df.method != "NN") & df.seed.isin(seeds)]
        per_seed = t.groupby("seed").accuracy.max()
        rows.append({"protokol": proto, "kombinasi": t.groupby(["method", "classifier"]).ngroups,
                     "rata_rata_maksimum_per_seed": per_seed.mean(), "min": per_seed.min(), "max": per_seed.max(),
                     "rata_rata_semua_kombinasi": t.accuracy.mean()})
    return pd.DataFrame(rows)


def stability(sels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, freq = [], []
    for method, g in sels[sels.method != "Tanpa FS"].groupby("method"):
        subs = [set(str(s).split()) if isinstance(s, str) else set() for s in g.features]
        pairs = list(itertools.combinations(subs, 2))
        jac = [len(a & b) / len(a | b) if a | b else 1.0 for a, b in pairs]
        rows.append({"method": method, "fold": len(subs), "n_fitur_mean": g.n_features.mean(),
                     "n_fitur_min": g.n_features.min(), "n_fitur_max": g.n_features.max(),
                     "jaccard_antar_fold": np.mean(jac), "subset_unik": len({frozenset(s) for s in subs})})
        for f in FEATURES:
            freq.append({"method": method, "feature": f, "persen_fold": 100 * np.mean([f in s for s in subs])})
    return pd.DataFrame(rows), pd.DataFrame(freq)


def heat(values: pd.DataFrame, title: str, out: Path, cmap, norm, fmt: str, label: str):
    fig, ax = plt.subplots(figsize=(8.4, 7.4), dpi=150)
    im = ax.imshow(values.values, cmap=cmap, norm=norm, aspect="auto")
    vmax = max(abs(norm.vmin), abs(norm.vmax)) if hasattr(norm, "vcenter") else norm.vmax
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values.values[i, j]
            if np.isnan(v):
                continue
            strong = abs(v) > 0.6 * vmax if hasattr(norm, "vcenter") else v > 0.6 * vmax
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8, color="white" if strong else "#0b0b0b")
    ax.set_xticks(range(values.shape[1]), values.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(values.shape[0]), values.index, fontsize=9)
    ax.set_title(title, fontsize=10)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(label, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    p1, sels = load_p1()
    p0 = load_p0()

    summ = p1.groupby(["method", "classifier"])[METRICS].agg(["mean", "std", "count"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(TABLES / "m7_summary.csv", index=False)

    pv = paired(p0, p1)
    base_gap = pv[pv.method == "Tanpa FS"][[f"{m}_selisih" for m in METRICS]].abs().to_numpy().max()
    assert base_gap < 1e-9, f"Tanpa FS P0 dan P1 harus identik, selisih {base_gap}"
    pv.to_csv(TABLES / "m7_p0_vs_p1.csv", index=False)

    eff = fs_effect(p1)
    eff.to_csv(TABLES / "m7_fs_effect_p1.csv", index=False)
    cl = claims(p0, p1)
    cl.to_csv(TABLES / "m7_paper_claims_p1.csv", index=False)
    bog = best_of_grid(p0, p1)
    bog.to_csv(TABLES / "m7_best_of_grid.csv", index=False)
    stab, freq = stability(sels)
    stab.to_csv(TABLES / "m7_stability.csv", index=False)
    freq.to_csv(TABLES / "m7_feature_frequency.csv", index=False)

    gap = pv.pivot(index="method", columns="classifier", values="accuracy_selisih").loc[METHOD_ORDER, CLF_ORDER]
    lim = max(1.0, float(np.nanmax(np.abs(gap.values))))
    heat(gap, "Selisih akurasi P0 - P1 (berpasangan per seed). Positif = P0 lebih optimis",
         FIGS / "m7_gap_accuracy_p0_minus_p1.png", DIV, TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim), "+.1f",
         "poin persen")
    effp = eff.pivot(index="method", columns="classifier", values="selisih").loc[METHOD_ORDER, CLF_ORDER]
    lim = max(1.0, float(np.nanmax(np.abs(effp.values))))
    heat(effp, "Selisih akurasi terhadap tanpa FS di bawah P1 (FS di dalam fold)",
         FIGS / "m7_fs_effect_accuracy_p1.png", DIV, TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim), "+.1f",
         "poin persen (biru = naik, merah = turun)")
    fq = freq.pivot(index="method", columns="feature", values="persen_fold").loc[METHOD_ORDER, FEATURES]
    blues = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#86b6ef", "#2a78d6", "#0d366b"])
    from matplotlib.colors import Normalize
    heat(fq, "Persentase fold yang memilih tiap fitur (P1)", FIGS / "m7_feature_frequency.png", blues,
         Normalize(vmin=0, vmax=100), ".0f", "% fold")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(pv[["method", "classifier", "n_seed", "accuracy_p0", "accuracy_p1", "accuracy_selisih",
              "accuracy_seed_p0_lebih_tinggi"]].round(2).to_string(index=False))
    print(cl.round(2).to_string(index=False))
    print(bog.round(2).to_string(index=False))
    print(stab.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
