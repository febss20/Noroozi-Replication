"""M4: delapan metode wrapper pada seluruh 297 record (protokol P0).

Konfigurasi utama (ditetapkan sebelum eksperimen, config/experiment.yaml):
  encoding numerik, BestFirst, inner fold 5, seed 1, KNN k = 1,
  forward/backward = WrapperSubsetEval(Logistic) + GreedyStepwise maju/mundur.
Varian sensitivitas: search (A3), encoding (A2), KNN k = 5 dan 7 (A6),
inner fold 10 (A6), stepwise logistic AIC (A5).

Keluaran:
  results/tables/m4_wrapper_subsets.csv
  results/subsets/m4_wrapper.yaml   subset konfigurasi utama untuk M6
  results/logs/m4_wrapper.json      opsi evaluator dan search
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT  # noqa: E402
from hdrep.data import FEATURES, load_clean  # noqa: E402
from hdrep.fs_filter import Selection, jaccard  # noqa: E402
from hdrep.fs_wrapper import WRAPPER_CLASSIFIERS, stepwise_logistic_aic, weka_wrapper  # noqa: E402
from hdrep.jvm import weka_jvm  # noqa: E402
from hdrep.protocols import load_arff  # noqa: E402

PAPER = yaml.safe_load((ROOT / "config" / "paper_table4.yaml").read_text(encoding="utf-8"))["wrapper"]
LOGISTIC = ("weka.classifiers.functions.Logistic", None)


def row(sel: Selection, encoding: str, paper_key: str, seconds: float, is_main: bool) -> dict:
    paper = PAPER[paper_key]
    return {
        "method": paper_key, "variant": sel.variant, "encoding": encoding, "utama": is_main,
        "n_replikasi": len(sel.features), "n_paper": len(paper),
        "jaccard": round(jaccard(sel.features, paper), 3),
        "sama_persis": set(sel.features) == set(paper),
        "fitur_replikasi": " ".join(sel.features),
        "hilang_dari_paper": " ".join(f for f in paper if f not in sel.features),
        "tambahan": " ".join(f for f in sel.features if f not in paper),
        "merit": sel.merits.get("best_merit"), "subsets_evaluated": sel.merits.get("subsets_evaluated"),
        "detik": round(seconds, 1),
    }


def main() -> int:
    rows, setups, main_subsets = [], {}, {}

    def record(sel, encoding, key, t0, is_main):
        rows.append(row(sel, encoding, key, time.perf_counter() - t0, is_main))
        setups[f"{key} | {sel.variant} | {encoding}"] = sel.setup
        if is_main:
            main_subsets[key] = sel.features
        print(f"{key:20s} {sel.variant:32s} {encoding:8s} n={len(sel.features):2d} "
              f"J={rows[-1]['jaccard']:.3f} {rows[-1]['detik']}s", flush=True)

    with weka_jvm():
        for encoding in ("numeric", "nominal"):
            data = load_arff(ROOT / "data" / "processed" / f"cleveland_297_{encoding}.arff")
            num = encoding == "numeric"
            for direction, key in (("GreedyStepwise", "Forward"), ("GreedyStepwise backward", "Backward")):
                t0 = time.perf_counter()
                sel = weka_wrapper(data, key, LOGISTIC, direction, folds=5)
                record(sel, encoding, key, t0, num)
            for key, clf in WRAPPER_CLASSIFIERS.items():
                for search in ("BestFirst", "GreedyStepwise"):
                    t0 = time.perf_counter()
                    sel = weka_wrapper(data, key, clf, search, folds=5)
                    record(sel, encoding, key, t0, num and search == "BestFirst")
            for k in ("5", "7"):
                t0 = time.perf_counter()
                sel = weka_wrapper(data, "KNN", ("weka.classifiers.lazy.IBk", ["-K", k]), "BestFirst", folds=5)
                sel.variant += f", k = {k}"
                record(sel, encoding, "KNN", t0, False)
            if num:
                for key, clf in WRAPPER_CLASSIFIERS.items():
                    t0 = time.perf_counter()
                    record(weka_wrapper(data, key, clf, "BestFirst", folds=10), encoding, key, t0, False)
                for direction, key in (("GreedyStepwise", "Forward"), ("GreedyStepwise backward", "Backward")):
                    t0 = time.perf_counter()
                    record(weka_wrapper(data, key, LOGISTIC, direction, folds=10), encoding, key, t0, False)

    df_clean = load_clean()
    for direction, key in (("forward", "Forward"), ("backward", "Backward")):
        t0 = time.perf_counter()
        feats = stepwise_logistic_aic(df_clean, FEATURES, "target", direction)
        sel = Selection(key, f"stepwise logistic AIC {direction}", feats,
                        merits={"best_merit": None, "subsets_evaluated": None})
        record(sel, "numeric", key, t0, False)

    tables = ROOT / "results" / "tables"
    df = pd.DataFrame(rows)
    df.to_csv(tables / "m4_wrapper_subsets.csv", index=False)
    (ROOT / "results" / "subsets" / "m4_wrapper.yaml").write_text(
        "# Subset konfigurasi utama M4: numerik, BestFirst, inner fold 5, KNN k = 1,\n"
        "# forward/backward = WrapperSubsetEval(Logistic) + GreedyStepwise\n"
        + yaml.safe_dump(main_subsets, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (ROOT / "results" / "logs" / "m4_wrapper.json").write_text(
        json.dumps({"setups": setups}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
