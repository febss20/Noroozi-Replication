"""M5 langkah 1: fitness SVM untuk semua 8.191 subset fitur tidak kosong.

Fitness = 10-fold CV SMO default Weka 3.9.7, seed 1, encoding numerik.
Disimpan akurasi dan precision kelas sakit (ASUMSI A7 dan variannya).

Keluaran: results/tables/m5_fitness_table.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT  # noqa: E402
from hdrep.fs_evolutionary import N_FEATURES, code_to_features, svm_cv_scores  # noqa: E402
from hdrep.jvm import weka_jvm  # noqa: E402
from hdrep.protocols import load_arff  # noqa: E402


def main() -> int:
    rows = []
    t0 = time.perf_counter()
    with weka_jvm():
        data = load_arff(ROOT / "data" / "processed" / "cleveland_297_numeric.arff")
        total = 2 ** N_FEATURES - 1
        for code in range(1, total + 1):
            acc, prec = svm_cv_scores(data, code)
            feats = code_to_features(code)
            rows.append({"code": code, "n_features": len(feats), "features": " ".join(feats),
                         "accuracy": acc, "precision": prec})
            if code % 1000 == 0:
                print(f"{code}/{total} subset, {time.perf_counter() - t0:.0f} detik", flush=True)
    out = ROOT / "results" / "tables" / "m5_fitness_table.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"selesai: {len(rows)} subset, {time.perf_counter() - t0:.0f} detik")
    return 0


if __name__ == "__main__":
    sys.exit(main())
