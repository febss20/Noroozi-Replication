"""M7b langkah 1: satu fold luar nested CV.

Pemakaian: python scripts/07c_nested.py <seed> <fold_luar 0-9>
Keluaran:  results/tables/nested/m7b_s<seed>_f<fold>_{selection,predictions,inner}.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT, load_config  # noqa: E402
from hdrep.jvm import weka_jvm  # noqa: E402
from hdrep.nested import run_outer_fold  # noqa: E402
from hdrep.protocols import load_arff  # noqa: E402


def main(seed: int, fold: int) -> int:
    cfg = load_config()
    out = ROOT / "results" / "tables" / "nested"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with weka_jvm():
        data = load_arff(ROOT / "data" / "processed" / "cleveland_297_numeric.arff")
        res = run_outer_fold(data, seed, fold, cfg["evolutionary"], folds=cfg["cv"]["folds"],
                             log=lambda m: print(f"[s{seed} f{fold}] inner {m}, {time.perf_counter() - t0:.0f} detik",
                                                 flush=True))
    stem = f"m7b_s{seed}_f{fold}"
    pd.DataFrame([res["selection"]]).to_csv(out / f"{stem}_selection.csv", index=False)
    pd.DataFrame(res["predictions"]).to_csv(out / f"{stem}_predictions.csv", index=False)
    pd.DataFrame(res["inner_scores"]).to_csv(out / f"{stem}_inner.csv", index=False)
    print(f"[s{seed} f{fold}] terpilih {res['selection']['method']} + {res['selection']['classifier']} "
          f"(inner {res['selection']['inner_accuracy']:.2f}), {time.perf_counter() - t0:.0f} detik", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), int(sys.argv[2])))
