"""M9 langkah 1: sensitivitas klaim utama (SVM + CFS/IG) terhadap A2 dan A9.

Paper menjalankan model ML di R 3.4.0 tanpa melaporkan hyperparameter SVM.
Pertanyaan: apakah ada konfigurasi SVM yang membuat SVM + CFS/IG mencapai 85,5
dan kenaikan +2,3 seperti klaim paper?

Varian SVM (SMO Weka 3.9.7): kernel polinomial E1 (default), C 0,1 dan 10,
polinomial E2, RBF gamma 0,01 (default Weka) dan 0,1, RBF gamma 0,1 dengan C 10.
Encoding numerik dan nominal (A2). Seed 1 sampai 10.
  P0: subset CFS/IG paper (Tabel 4), protokol paper
  P1: CFS dan Information Gain di dalam fold

Keluaran: results/tables/m9_svm_runs.csv, results/tables/m9_svm_summary.csv, results/logs/m9_svm.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT, load_config  # noqa: E402
from hdrep.jvm import weka_jvm  # noqa: E402
from hdrep.metrics import METRICS  # noqa: E402
from hdrep.p1 import run_repeat  # noqa: E402
from hdrep.protocols import load_arff, p0_crossvalidate, subset_data  # noqa: E402
from hdrep.stats import holm, wilcoxon_paired  # noqa: E402

RBF = "weka.classifiers.functions.supportVector.RBFKernel"
POLY = "weka.classifiers.functions.supportVector.PolyKernel"
VARIANTS = {
    "Poly E1, C 1 (default)": [],
    "Poly E1, C 0,1": ["-C", "0.1"],
    "Poly E1, C 10": ["-C", "10"],
    "Poly E2, C 1": ["-K", f"{POLY} -E 2.0"],
    "RBF gamma 0,01, C 1": ["-K", f"{RBF} -G 0.01"],
    "RBF gamma 0,1, C 1": ["-K", f"{RBF} -G 0.1"],
    "RBF gamma 0,1, C 10": ["-C", "10", "-K", f"{RBF} -G 0.1"],
}


def smo(opts):
    from weka.classifiers import Classifier

    c = Classifier(classname="weka.classifiers.functions.SMO")
    if opts:
        c.options = opts
    return c


def main() -> int:
    cfg = load_config()
    seeds = cfg["cv"]["sensitivity_seeds"]
    paper_cfs = yaml.safe_load((ROOT / "config" / "paper_table4.yaml").read_text(encoding="utf-8"))["filter"]["CFS"]
    rows, cmdlines = [], {}
    with weka_jvm():
        for v, opts in VARIANTS.items():
            cmdlines[v] = smo(opts).to_commandline()
            kernel = RBF if "RBF" in v else POLY
            assert kernel in cmdlines[v], cmdlines[v]
        for encoding in ("numeric", "nominal"):
            data = load_arff(ROOT / "data" / "processed" / f"cleveland_297_{encoding}.arff")
            sub = subset_data(data, paper_cfs)
            factories = {v: (lambda o=o: smo(o)) for v, o in VARIANTS.items()}
            for seed in seeds:
                for v, opts in VARIANTS.items():
                    for method, d in (("Tanpa FS", data), ("CFS/IG paper", sub)):
                        m = p0_crossvalidate(smo(opts), d, 10, seed).metrics["positive"]
                        rows.append({"encoding": encoding, "protokol": "P0", "svm": v, "method": method, "seed": seed, **m})
                res = run_repeat(data, seed, ["Tanpa FS", "CFS", "InfoGain"], cfg["evolutionary"],
                                 log=lambda *_: None, classifiers=factories)
                for r in res.metrics:
                    if r["averaging"] == "positive":
                        rows.append({"encoding": encoding, "protokol": "P1", "svm": r["classifier"],
                                     "method": r["method"], "seed": seed, **{k: r[k] for k in METRICS}})
                print(f"{encoding} seed {seed} selesai", flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(ROOT / "results" / "tables" / "m9_svm_runs.csv", index=False)
    summ = []
    for (enc, proto, v), g in runs.groupby(["encoding", "protokol", "svm"], sort=False):
        base = g[g.method == "Tanpa FS"].set_index("seed").accuracy
        for method in [m for m in g.method.unique() if m != "Tanpa FS"]:
            a = g[g.method == method].set_index("seed").accuracy.loc[base.index]
            w = wilcoxon_paired(a.to_numpy(), base.to_numpy())
            summ.append({"encoding": enc, "protokol": proto, "svm": v, "method": method,
                         "acc_fs_mean": a.mean(), "acc_fs_max": a.max(), "acc_tanpa_fs_mean": base.mean(),
                         "selisih_mean": (a - base).mean(), "seed_naik": int((a > base + 1e-9).sum()),
                         "seed_turun": int((a < base - 1e-9).sum()),
                         "seed_mencapai_85_5": int((a >= 85.5).sum()), "wilcoxon_p": w["p"]})
    summ = pd.DataFrame(summ)
    summ["wilcoxon_p_holm"] = holm(summ.wilcoxon_p.tolist())
    summ.to_csv(ROOT / "results" / "tables" / "m9_svm_summary.csv", index=False)
    (ROOT / "results" / "logs" / "m9_svm.json").write_text(
        json.dumps({"smo_commandlines": cmdlines}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False))
    print("seed mencapai 85,5 (semua varian, P0 CFS/IG paper):",
          int(summ[(summ.protokol == "P0")].seed_mencapai_85_5.sum()), "dari", 10 * len(VARIANTS) * 2)
    print("selisih maks:", round(float(np.max(summ.selisih_mean)), 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
