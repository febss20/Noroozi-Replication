"""M6 langkah 1: grid protokol P0 untuk satu jalur subset.

Jalur:
  paper      subset dari Tabel 4 paper (config/paper_table4.yaml, FAKTA)
  replikasi  subset konfigurasi utama M3, M4, M5 (results/subsets/m3_*.yaml, m4_*, m5_*)

Setiap jalur: 16 metode FS + baseline 13 fitur, x 7 classifier, x seed 1 sampai 10,
encoding numerik, metrik kelas sakit dan weighted. Prediksi per instance disimpan
untuk seed 1 (dipakai uji McNemar di M8).

Pemakaian: python scripts/06_grid_p0.py paper|replikasi
Keluaran:  results/tables/m6_runs_<jalur>.csv, results/predictions/m6_seed1_<jalur>.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT, load_config  # noqa: E402
from hdrep.classifiers import PAPER_CLASSIFIERS, make  # noqa: E402
from hdrep.data import FEATURES  # noqa: E402
from hdrep.jvm import weka_jvm  # noqa: E402
from hdrep.metrics import METRICS  # noqa: E402
from hdrep.protocols import load_arff, p0_crossvalidate, subset_data  # noqa: E402

GROUPS = {"filter": "m3_filter.yaml", "wrapper": "m4_wrapper.yaml", "evolutionary": "m5_evolutionary.yaml"}


def load_subsets(track: str) -> list[tuple[str, str, list[str]]]:
    out = [("baseline", "Tanpa FS", list(FEATURES))]
    if track == "paper":
        paper = yaml.safe_load((ROOT / "config" / "paper_table4.yaml").read_text(encoding="utf-8"))
        for group in GROUPS:
            out += [(group, m, f) for m, f in paper[group].items()]
    else:
        for group, fname in GROUPS.items():
            subs = yaml.safe_load((ROOT / "results" / "subsets" / fname).read_text(encoding="utf-8"))
            out += [(group, m, f) for m, f in subs.items()]
    return out


def main(track: str) -> int:
    cfg = load_config()
    folds, seeds = cfg["cv"]["folds"], cfg["cv"]["sensitivity_seeds"]
    rows, preds = [], []
    t0 = time.perf_counter()
    with weka_jvm():
        data = load_arff(ROOT / "data" / "processed" / "cleveland_297_numeric.arff")
        for group, method, feats in load_subsets(track):
            sub = subset_data(data, feats)
            for clf in PAPER_CLASSIFIERS:
                for seed in seeds:
                    res = p0_crossvalidate(make(clf), sub, folds, seed, with_predictions=seed == seeds[0])
                    for avg, vals in res.metrics.items():
                        rows.append({"track": track, "group": group, "method": method, "n_features": len(feats),
                                     "classifier": clf, "seed": seed, "averaging": avg,
                                     **{m: vals[m] for m in METRICS}})
                    for p in res.predictions:
                        preds.append({"track": track, "method": method, "classifier": clf, **p})
            print(f"{track} {method:24s} selesai, {time.perf_counter() - t0:.0f} detik", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / f"m6_runs_{track}.csv", index=False)
    pd.DataFrame(preds).to_csv(ROOT / "results" / "predictions" / f"m6_seed1_{track}.csv", index=False)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("paper", "replikasi"):
        sys.exit("Pemakaian: python scripts/06_grid_p0.py paper|replikasi")
    sys.exit(main(sys.argv[1]))
