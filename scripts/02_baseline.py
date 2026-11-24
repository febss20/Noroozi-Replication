"""M2: baseline 7 classifier tanpa feature selection, protokol P0.

Konfigurasi utama: encoding numerik (A2), 10-fold CV seed 1 (A11), default
Weka 3.9.7 (A9). Sensitivitas: seed 1 sampai 10 dan encoding nominal.
Metrik dihitung untuk kelas sakit dan weighted average (A10).

Keluaran:
  results/tables/m2_baseline_runs.csv     semua run (encoding x seed x classifier x rata-rata)
  results/tables/m2_baseline_main.csv     konfigurasi utama
  results/tables/m2_seed_spread.csv       rata-rata, sd, min, max untuk seed 1 sampai 10
  results/tables/m2_vs_paper.csv          pembanding nilai baseline paper
  results/tables/m2_sensitivity_a9.csv    varian hyperparameter RF dan SVM (A9)
  results/predictions/m2_numeric_seed1_<classifier>.csv prediksi per instance (untuk M8)
  results/logs/m2_baseline.json           opsi classifier dan ringkasan
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT, load_config  # noqa: E402
from hdrep.classifiers import PAPER_CLASSIFIERS, describe, make  # noqa: E402
from hdrep.jvm import weka_jvm, weka_version  # noqa: E402
from hdrep.metrics import METRICS  # noqa: E402
from hdrep.protocols import load_arff, p0_crossvalidate  # noqa: E402

# FAKTA dari paper: Tabel 6 ([P] hal. 11) dan teks hasil ([P] hal. 9)
PAPER_BASELINE = [
    # (metrik, classifier, nilai, sumber)
    ("accuracy", "SVM", 83.165, "teks hal. 9 (Tabel 6: 83,2)"),
    ("specificity", "SVM", 89.4, "teks hal. 9 dan Tabel 6"),
    ("precision", "SVM", 86.0, "teks hal. 9 dan Tabel 6"),
    ("accuracy", "BayesNet", 81.3, "teks hal. 9 (Discussion 83,0, Tabel 6 83,2)"),
    ("f_measure", "BayesNet", 81.3, "teks hal. 9 dan Tabel 6"),
    ("roc_area", "BayesNet", 90.3, "teks hal. 9 dan Tabel 6"),
    ("prc_area", "BayesNet", 90.0, "teks hal. 9 dan Tabel 6"),
    ("sensitivity", "MLP", 81.0, "teks hal. 9 dan Tabel 6"),
]
# Model terbaik per metrik sebelum FS menurut Tabel 6 paper
PAPER_BEST = {"accuracy": "SVM, Bayes Net", "sensitivity": "MLP", "specificity": "SVM", "precision": "SVM",
              "f_measure": "Bayes Net", "roc_area": "Bayes Net", "prc_area": "Bayes Net"}


def main() -> int:
    cfg = load_config()
    folds = cfg["cv"]["folds"]
    seeds = cfg["cv"]["sensitivity_seeds"]
    main_seed = cfg["cv"]["seed"]
    tables = ROOT / "results" / "tables"
    preds_dir = ROOT / "results" / "predictions"
    tables.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    rows, options = [], {}
    with weka_jvm():
        for encoding in ("numeric", "nominal"):
            data = load_arff(ROOT / "data" / "processed" / f"cleveland_297_{encoding}.arff")
            for seed in seeds:
                for name in PAPER_CLASSIFIERS:
                    cls = make(name)
                    options[name] = describe(cls)
                    keep = encoding == "numeric" and seed == main_seed
                    res = p0_crossvalidate(cls, data, folds, seed, with_predictions=keep)
                    for avg, vals in res.metrics.items():
                        rows.append({"encoding": encoding, "seed": seed, "classifier": name, "averaging": avg,
                                     **{m: vals[m] for m in METRICS}, "build_seconds": res.build_seconds})
                    if keep:
                        pd.DataFrame(res.predictions).to_csv(preds_dir / f"m2_numeric_seed1_{name}.csv", index=False)
                print(f"selesai encoding={encoding} seed={seed}", flush=True)
        # Sensitivitas A9: beberapa hyperparameter non-default (encoding numerik, seed 1 sampai 10)
        data = load_arff(ROOT / "data" / "processed" / "cleveland_297_numeric.arff")
        variants = {
            "RandomForest -I 10": ("RandomForest", ["-I", "10"]),
            "RandomForest -I 100 (default)": ("RandomForest", None),
            "RandomForest -I 500": ("RandomForest", ["-I", "500"]),
            "SVM -N 0 normalisasi (default)": ("SVM", None),
            "SVM -N 1 standardisasi": ("SVM", ["-N", "1"]),
            "SVM -N 2 tanpa normalisasi": ("SVM", ["-N", "2"]),
        }
        sens_rows = []
        for label, (name, opts) in variants.items():
            for seed in seeds:
                res = p0_crossvalidate(make(name, opts), data, folds, seed)
                sens_rows.append({"varian": label, "seed": seed, **res.metrics["positive"]})
        version = weka_version()

    runs = pd.DataFrame(rows)
    runs.to_csv(tables / "m2_baseline_runs.csv", index=False)

    main_df = runs[(runs.encoding == "numeric") & (runs.seed == main_seed)].drop(columns=["encoding", "seed"])
    main_df.round(3).to_csv(tables / "m2_baseline_main.csv", index=False)

    spread = (runs[runs.encoding == "numeric"].groupby(["averaging", "classifier"])[METRICS]
              .agg(["mean", "std", "min", "max"]).round(3))
    spread.to_csv(tables / "m2_seed_spread.csv")

    sens = pd.DataFrame(sens_rows)
    sens.to_csv(tables / "m2_sensitivity_a9_runs.csv", index=False)
    sens.groupby("varian", sort=False)[METRICS].agg(["mean", "std"]).round(3).to_csv(
        tables / "m2_sensitivity_a9.csv")

    pos = main_df[main_df.averaging == "positive"].set_index("classifier")
    wtd = main_df[main_df.averaging == "weighted"].set_index("classifier")
    num_pos = runs[(runs.encoding == "numeric") & (runs.averaging == "positive")]
    num_wtd = runs[(runs.encoding == "numeric") & (runs.averaging == "weighted")]
    comp = []
    for metric, clf, value, source in PAPER_BASELINE:
        sp = num_pos[num_pos.classifier == clf][metric]
        sw = num_wtd[num_wtd.classifier == clf][metric]
        comp.append({
            "metrik": metric, "classifier": clf, "paper": value, "sumber_paper": source,
            "replikasi_sakit_seed1": round(pos.loc[clf, metric], 3),
            "selisih_sakit": round(pos.loc[clf, metric] - value, 3),
            "replikasi_weighted_seed1": round(wtd.loc[clf, metric], 3),
            "selisih_weighted": round(wtd.loc[clf, metric] - value, 3),
            "rentang_sakit_seed1_10": f"{sp.min():.1f} sampai {sp.max():.1f}",
            "rentang_weighted_seed1_10": f"{sw.min():.1f} sampai {sw.max():.1f}",
        })
    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(tables / "m2_vs_paper.csv", index=False)

    best = {}
    for avg, df in (("positive", pos), ("weighted", wtd)):
        best[avg] = {m: {"classifier": df[m].idxmax(), "value": round(float(df[m].max()), 3)} for m in METRICS}

    log = {"weka": version, "folds": folds, "main_seed": main_seed, "seeds": seeds,
           "classifier_options": options, "best_per_metric_seed1_numeric": best,
           "paper_best_before_fs": PAPER_BEST}
    (ROOT / "results" / "logs" / "m2_baseline.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    print(pos[METRICS].round(2))
    print(comp_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
