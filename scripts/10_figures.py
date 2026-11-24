"""M10: gambar ringkas untuk laporan (G1 sampai G5, G8).

G1 diagram protokol P0, P1, dan nested CV
G2 akurasi tanpa FS per classifier di 10 seed, dengan angka paper
G3 tujuh klaim Tabel 6: nilai paper vs replikasi P0 dan P1
G4 histogram akurasi SVM untuk 8.191 subset fitur, dengan subset paper
G5 bias P0 - P1 per kelompok metode
G8 akurasi prosedur "pilih kombinasi terbaik": P0, P1, nested CV, paper (dibuat bila hasil M7b ada)
Keluaran: results/figures/g*.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "results" / "tables", ROOT / "results" / "figures"
BLUE, ORANGE, AQUA, YELLOW, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
INK, MUTED, GRID, LIGHT = "#0b0b0b", "#52514e", "#e1e0d9", "#eef3fb"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 11})
CLF_LABEL = {"BayesNet": "Bayes Net", "NaiveBayes": "Naive Bayes", "MLP": "MLP", "SVM": "SVM",
             "LogitBoost": "LogitBoost", "J48": "J48", "RandomForest": "Random Forest"}


def save(fig, name):
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / name, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("tersimpan", name)


def box(ax, x, y, w, h, text, strong=False, color=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color if strong else LIGHT, ec=color, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6,
            color="white" if strong else INK, fontweight="bold" if strong else "normal")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))


def g1_protocols():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.axis("off")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    w, h = 1.9, 0.75
    rows = [
        (4.55, "P0: protokol paper", [("297 record", False), ("FS pada\nseluruh data", True), ("Subset tetap", False),
                                     ("10-fold CV\nclassifier", False), ("Akurasi", False)], RED),
        (2.75, "P1: FS di dalam fold", [("297 record", False), ("Bagi 10 fold", False), ("FS hanya pada\nfold latih", True),
                                       ("Latih dan uji\nper fold", False), ("Akurasi", False)], BLUE),
        (0.95, "Nested CV: pilih kombinasi\ndi dalam loop dalam", [("Fold latih luar", False), ("Inner 10-fold:\nnilai 105 kombinasi (P1)", True),
                                                    ("Pilih kombinasi\nterbaik", False), ("Latih ulang,\nuji fold luar", False),
                                                    ("Akurasi\nprosedur", False)], AQUA),
    ]
    for y, label, steps, color in rows:
        ax.text(0.05, y + h + 0.18, label, fontsize=10, fontweight="bold", color=INK, va="bottom")
        for i, (text, strong) in enumerate(steps):
            x = 0.05 + i * 2.2
            box(ax, x, y, w, h, text, strong, color)
            if i:
                arrow(ax, x - 0.3, y + h / 2, x, y + h / 2)
    ax.text(0.05, 0.25, "Kotak berwarna penuh = langkah yang menentukan apakah data uji ikut memengaruhi pemilihan.",
            fontsize=8.5, color=MUTED)
    save(fig, "g1_protokol.png")


def g2_seed_variation():
    r = pd.read_csv(T / "m2_baseline_runs.csv")
    r = r[(r.encoding == "numeric") & (r.averaging == "positive")]
    order = r.groupby("classifier").accuracy.mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    rng = np.random.default_rng(1)
    for i, c in enumerate(order):
        v = r[r.classifier == c].accuracy.to_numpy()
        ax.plot([v.min(), v.max()], [i, i], color="#c3c2b7", lw=2, zorder=1)
        ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), s=26, color=BLUE, zorder=2, edgecolor="white", lw=0.6)
        ax.text(86.4, i, f"{v.min():.1f} sampai {v.max():.1f}".replace(".", ","), va="center", fontsize=8, color=MUTED)
    ax.axvline(83.165, color=ORANGE, lw=1.6, ls="--")
    ax.text(83.05, -0.95, "SVM paper\nsebelum FS: 83,2", color=ORANGE, fontsize=8, ha="right", va="center")
    ax.axvline(85.5, color=RED, lw=1.6, ls="--")
    ax.text(85.4, -0.95, "terbaik paper\nsesudah FS: 85,5", color=RED, fontsize=8, ha="right", va="center")
    ax.set_yticks(range(len(order)), [CLF_LABEL[c] for c in order])
    ax.set_xlim(75, 86.3)
    ax.set_xlabel("Akurasi tanpa feature selection (%), 10-fold CV. Kolom kanan: rentang 10 seed")
    ax.set_title("Variasi akurasi karena pembagian fold (seed 1 sampai 10)")
    ax.set_ylim(-1.5, len(order) - 0.4)
    ax.grid(axis="y", visible=False)
    save(fig, "g2_variasi_seed.png")


def g3_claims():
    p0 = pd.read_csv(T / "m6_paper_claims.csv")
    p0 = p0[(p0.jalur == "paper")].drop_duplicates(["metrik"])
    p1 = pd.read_csv(T / "m7_paper_claims_p1.csv")
    p1 = p1[p1.protokol == "P1"].drop_duplicates(["metrik"])
    labels = {"accuracy": "Accuracy\nSVM + CFS", "sensitivity": "Sensitivity\nMLP + GA",
              "specificity": "Specificity\nSVM + Wrapper-NB", "precision": "Precision\nSVM + CFS",
              "f_measure": "F-measure\nSVM + CFS", "roc_area": "ROC area\nBayes Net + Wrapper-LR",
              "prc_area": "PRC area\nBayes Net + Wrapper-NN"}
    metrics = list(labels)
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for i, m in enumerate(metrics):
        a = p0[p0.metrik == m].iloc[0]
        b = p1[p1.metrik == m].iloc[0]
        ax.plot([a.replikasi_min, a.replikasi_max], [i + 0.15] * 2, color=BLUE, lw=2.2, alpha=0.6)
        ax.scatter(a.replikasi_mean, i + 0.15, color=BLUE, s=40, zorder=3, label="P0 subset paper (10 seed)" if i == 0 else None)
        ax.plot([b["min"], b["max"]], [i - 0.15] * 2, color=AQUA, lw=2.2, alpha=0.6)
        ax.scatter(b["mean"], i - 0.15, color=AQUA, s=40, marker="s", zorder=3,
                   label="P1 FS di dalam fold" if i == 0 else None)
        ax.scatter(a.paper_nilai, i, color=RED, s=70, marker="D", zorder=4, label="Paper (Tabel 6)" if i == 0 else None)
        ax.text(a.paper_nilai + 0.25, i + 0.02, f"{a.paper_nilai:.1f}".replace(".", ","), fontsize=8, color=RED, va="center")
    ax.set_yticks(range(len(metrics)), [labels[m] for m in metrics], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Nilai metrik (%). Garis = rentang 10 seed (P1 PRC: 3 seed), titik = rata-rata")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=8.5)
    ax.set_title("Tujuh klaim Tabel 6 paper dibandingkan dengan replikasi", pad=28)
    ax.grid(axis="y", visible=False)
    save(fig, "g3_klaim_tabel6.png")


def g4_landscape():
    t = pd.read_csv(T / "m5_fitness_table.csv")
    p = pd.read_csv(T / "m5_paper_subsets_fitness.csv").set_index("method")
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.hist(t.accuracy, bins=np.arange(50, 87, 0.674), color="#86b6ef", edgecolor="white", lw=0.5)
    marks = [("ABC paper", p.loc["ABC", "accuracy"], RED, 0.93, "right"),
             ("Semua 13 fitur =\nCFS/IG/SU paper", p.loc["semua 13 fitur", "accuracy"], BLUE, 0.93, "right"),
             ("Optimum\nglobal", t.accuracy.max(), ORANGE, 0.72, "left")]
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ymax = ax.get_ylim()[1]
    for label, x, color, frac, ha in marks:
        ax.axvline(x, color=color, lw=1.6, ls="--")
        dx = -0.35 if ha == "right" else 0.35
        ax.text(x + dx, ymax * frac, f"{label}\n{x:.2f}".replace(".", ","), color=color, fontsize=8, ha=ha, va="top",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
    ax.set_xlabel("Akurasi SVM 10-fold CV, seed 1 (%)")
    ax.set_ylabel("Jumlah subset")
    ax.set_title("Akurasi SVM untuk semua 8.191 subset fitur")
    ax.set_xlim(50, 88.5)
    save(fig, "g4_lanskap_subset.png")


def g5_bias():
    pv = pd.read_csv(T / "m7_p0_vs_p1.csv")
    pv = pv[pv.method != "Tanpa FS"].copy()
    grp = {m: "Filter" for m in ("CFS", "InfoGain", "GainRatio", "Relief", "SymmetricalUncertainty")}
    grp.update({m: "Evolusioner" for m in ("GA", "PSO", "ABC")})
    pv["kelompok"] = pv.method.map(grp).fillna("Wrapper")
    order = ["Filter", "Evolusioner", "Wrapper"]
    colors = {"Filter": AQUA, "Evolusioner": YELLOW, "Wrapper": ORANGE}
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    rng = np.random.default_rng(2)
    for i, g in enumerate(order):
        v = pv[pv.kelompok == g].accuracy_selisih.to_numpy()
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=22, color=colors[g], alpha=0.85, edgecolor="white", lw=0.5)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.text(v.max() + 0.2, i, f"rata-rata +{v.mean():.2f}".replace(".", ","), va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(3), [f"{g}\n({(pv.kelompok == g).sum()} kombinasi)" for g in order])
    ax.set_xlabel("Selisih akurasi P0 - P1 (poin persen). Positif = protokol paper lebih optimis")
    ax.set_title("Bias optimis akibat feature selection pada seluruh data")
    ax.grid(axis="y", visible=False)
    save(fig, "g5_bias_p0_p1.png")


def g8_nested():
    f = T / "m7b_summary.csv"
    if not f.exists():
        print("lewati G8: hasil nested belum ada")
        return
    s = pd.read_csv(f).set_index("estimasi")
    per_seed = pd.read_csv(T / "m7b_per_seed.csv")
    p0 = pd.read_csv(T / "m6_runs_replikasi.csv")
    base = p0[(p0.averaging == "positive") & (p0.method == "Tanpa FS") & (p0.classifier == "SVM")
              & p0.seed.isin(per_seed.seed)].accuracy.mean()
    order = list(s.index)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.axvline(base, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(base - 0.08, len(order) - 0.55, f"SVM tanpa FS, {base:.2f}".replace(".", ","), fontsize=8.5,
            color=MUTED, ha="right", va="center")
    for i, (k, row) in enumerate(s.iterrows()):
        c = RED if "Paper" in k else (BLUE if "P0" in k else (AQUA if "P1" in k else ORANGE))
        sd = 0 if pd.isna(row.sd_antar_seed) else row.sd_antar_seed
        if sd:
            ax.errorbar(row.akurasi, i, xerr=sd, color=c, lw=1.6, capsize=3, zorder=2)
        ax.scatter(row.akurasi, i, s=60, color=c, zorder=3, edgecolor="white", lw=1)
        ax.text(row.akurasi + max(sd, 0.1) + 0.12, i, f"{row.akurasi:.2f}".replace(".", ","), va="center",
                fontsize=9, color=INK, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_yticks(range(len(order)), order, fontsize=9)
    ax.set_ylim(len(order) - 0.2, -0.7)
    ax.set_xlim(79, 87)
    ax.set_xlabel("Akurasi (%), rata-rata seed 1 sampai 3, garis = ±1 sd antar seed")
    ax.set_title("Akurasi dari prosedur memilih kombinasi terbaik")
    ax.grid(axis="y", visible=False)
    save(fig, "g8_nested_cv.png")


if __name__ == "__main__":
    g1_protocols()
    g2_seed_variation()
    g3_claims()
    g4_landscape()
    g5_bias()
    g8_nested()
