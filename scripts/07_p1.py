"""M7 langkah 1: protokol P1 untuk satu ulangan (seed) dan satu bagian metode.

Bagian:
  utama  Tanpa FS + 15 metode FS (semua kecuali wrapper NN), ulangan 1 sampai 10
  nn     wrapper NN saja, ulangan 1 sampai 3 (ASUMSI A12: dikurangi karena
         wrapper MLP sekitar 100 detik per fold)

Konfigurasi FS sama dengan konfigurasi utama M3, M4, M5, tetapi dijalankan
pada setiap fold latih.

Pemakaian: python scripts/07_p1.py <seed> utama|nn
Keluaran:  results/tables/p1/m7_<bagian>_r<seed>_{metrics,selections}.csv
           results/predictions/m7_<bagian>_r1.csv (hanya seed 1)
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT, load_config  # noqa: E402
from hdrep.jvm import weka_jvm  # noqa: E402
from hdrep.p1 import ALL_METHODS, run_repeat  # noqa: E402
from hdrep.protocols import load_arff  # noqa: E402


def main(seed: int, part: str) -> int:
    cfg = load_config()
    methods = ["NN"] if part == "nn" else [m for m in ALL_METHODS if m != "NN"]
    out_dir = ROOT / "results" / "tables" / "p1"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with weka_jvm():
        data = load_arff(ROOT / "data" / "processed" / "cleveland_297_numeric.arff")
        res = run_repeat(data, seed, methods, cfg["evolutionary"], folds=cfg["cv"]["folds"],
                         keep_predictions=seed == 1,
                         log=lambda msg: print(f"[{part} r{seed}] {msg}, {time.perf_counter() - t0:.0f} detik", flush=True))
    pd.DataFrame(res.metrics).to_csv(out_dir / f"m7_{part}_r{seed}_metrics.csv", index=False)
    pd.DataFrame(res.selections).to_csv(out_dir / f"m7_{part}_r{seed}_selections.csv", index=False)
    if res.predictions:
        pd.DataFrame(res.predictions).to_csv(ROOT / "results" / "predictions" / f"m7_{part}_r{seed}.csv", index=False)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("utama", "nn"):
        sys.exit("Pemakaian: python scripts/07_p1.py <seed> utama|nn")
    sys.exit(main(int(sys.argv[1]), sys.argv[2]))
