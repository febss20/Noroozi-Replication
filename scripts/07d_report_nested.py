"""M7b langkah 2: ringkasan nested CV.

Membandingkan akurasi jujur prosedur "pilih kombinasi terbaik" (nested CV) dengan:
  * maksimum per seed dari kombinasi yang sama di P0 (FS pada seluruh data) dan P1 (FS di dalam fold),
    yaitu angka yang akan dilaporkan bila pemenang dipilih setelah melihat hasil evaluasi
  * rata-rata akurasi dalam (inner) kombinasi terpilih, yaitu estimasi optimis loop dalam
  * angka paper (85,5)

Keluaran:
  results/tables/m7b_summary.csv
  results/tables/m7b_per_seed.csv
  results/tables/m7b_selections.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT  # noqa: E402
from hdrep.nested import CANDIDATE_METHODS  # noqa: E402

T = ROOT / "results" / "tables"


def main() -> int:
    d = T / "nested"
    sel = pd.concat([pd.read_csv(f) for f in sorted(d.glob("m7b_*_selection.csv"))]).sort_values(["seed", "outer_fold"])
    preds = pd.concat([pd.read_csv(f) for f in sorted(d.glob("m7b_*_predictions.csv"))])
    assert len(sel) == 30 and len(preds) == 3 * 297, (len(sel), len(preds))
    sel.to_csv(T / "m7b_selections.csv", index=False)

    seeds = sorted(sel.seed.unique())
    p0 = pd.read_csv(T / "m6_runs_replikasi.csv")
    p1 = pd.concat([pd.read_csv(f) for f in sorted((T / "p1").glob("m7_*_metrics.csv"))]).rename(columns={"repeat": "seed"})
    rows = []
    for s in seeds:
        pr = preds[preds.seed == s]
        acc = 100 * (pr.actual == pr.predicted).mean()
        tp = ((pr.actual == 1) & (pr.predicted == 1)).sum()
        sens = 100 * tp / (pr.actual == 1).sum()
        spec = 100 * ((pr.actual == 0) & (pr.predicted == 0)).sum() / (pr.actual == 0).sum()
        out = {"seed": s, "nested_accuracy": acc, "nested_sensitivity": sens, "nested_specificity": spec,
               "inner_best_mean": sel[sel.seed == s].inner_accuracy.mean()}
        for name, df in (("P0", p0), ("P1", p1)):
            t = df[(df.averaging == "positive") & (df.seed == s) & df.method.isin(CANDIDATE_METHODS)]
            out[f"{name}_max"] = t.accuracy.max()
            out[f"{name}_max_kombinasi"] = "+".join(t.loc[t.accuracy.idxmax(), ["method", "classifier"]])
            out[f"{name}_mean_semua"] = t.accuracy.mean()
        rows.append(out)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(T / "m7b_per_seed.csv", index=False)

    summary = pd.DataFrame([
        {"estimasi": "Paper (SVM + CFS, Tabel 6)", "akurasi": 85.5},
        {"estimasi": "P0: maksimum dari 105 kombinasi", "akurasi": per_seed.P0_max.mean()},
        {"estimasi": "Loop dalam: akurasi kombinasi terpilih", "akurasi": per_seed.inner_best_mean.mean()},
        {"estimasi": "P1: maksimum dari 105 kombinasi", "akurasi": per_seed.P1_max.mean()},
        {"estimasi": "Nested CV: akurasi jujur prosedur", "akurasi": per_seed.nested_accuracy.mean()},
        {"estimasi": "P1: rata-rata semua kombinasi", "akurasi": per_seed.P1_mean_semua.mean()},
    ])
    summary["sd_antar_seed"] = [np.nan, per_seed.P0_max.std(), per_seed.inner_best_mean.std(), per_seed.P1_max.std(),
                                per_seed.nested_accuracy.std(), per_seed.P1_mean_semua.std()]
    summary.to_csv(T / "m7b_summary.csv", index=False)

    freq = sel.groupby(["method", "classifier"]).size().sort_values(ascending=False).rename("fold_luar")
    pd.set_option("display.width", 220)
    print(per_seed.round(2).to_string(index=False))
    print(summary.round(2).to_string(index=False))
    print(freq.to_string())
    print("seri rata-rata:", sel.n_seri.mean(), "fitur rata-rata:", sel.n_fitur.mean())
    return 0


if __name__ == "__main__":
    sys.exit(main())
