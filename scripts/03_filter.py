"""M3: lima metode filter pada seluruh 297 record (protokol P0).

Pembanding: Tabel 4 dan 5 paper (config/paper_table4.yaml).
Varian: search CFS (A3), aturan ranker threshold 0 vs top-k (A4), encoding numerik vs nominal (A2).

Keluaran:
  results/tables/m3_filter_subsets.csv   subset per metode, varian, encoding + Jaccard vs paper
  results/tables/m3_filter_merits.csv    merit setiap fitur per metode ranker
  results/subsets/m3_filter.yaml         subset konfigurasi utama untuk M6
  results/logs/m3_filter.json            opsi evaluator dan search
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT  # noqa: E402
from hdrep.fs_filter import CFS_SEARCHES, RANKER_EVALUATORS, cfs, jaccard, ranker_selection  # noqa: E402
from hdrep.jvm import weka_jvm  # noqa: E402
from hdrep.protocols import load_arff  # noqa: E402

PAPER = yaml.safe_load((ROOT / "config" / "paper_table4.yaml").read_text(encoding="utf-8"))["filter"]
MAIN = {"encoding": "numeric", "CFS": "BestFirst", "ranker": "threshold 0"}


def row(sel, encoding: str) -> dict:
    paper = PAPER[sel.method]
    return {
        "method": sel.method, "variant": sel.variant, "encoding": encoding,
        "n_replikasi": len(sel.features), "n_paper": len(paper),
        "jaccard": round(jaccard(sel.features, paper), 3),
        "sama_persis": set(sel.features) == set(paper),
        "fitur_replikasi": " ".join(sel.features),
        "hilang_dari_paper": " ".join(f for f in paper if f not in sel.features),
        "tambahan": " ".join(f for f in sel.features if f not in paper),
    }


def main() -> int:
    rows, merits, setups, main_subsets = [], [], {}, {}
    with weka_jvm():
        for encoding in ("numeric", "nominal"):
            data = load_arff(ROOT / "data" / "processed" / f"cleveland_297_{encoding}.arff")
            for search in CFS_SEARCHES:
                sel = cfs(data, search)
                rows.append(row(sel, encoding))
                setups[f"CFS {search}"] = sel.setup
                if encoding == MAIN["encoding"] and search == MAIN["CFS"]:
                    main_subsets["CFS"] = sel.features
            for method in RANKER_EVALUATORS:
                for rule in ("threshold0", "topk"):
                    sel = ranker_selection(data, method, rule, k=len(PAPER[method]))
                    rows.append(row(sel, encoding))
                    setups[method] = sel.setup
                    if encoding == MAIN["encoding"] and sel.variant == MAIN["ranker"]:
                        main_subsets[method] = sel.features
                    if rule == "threshold0":
                        for rank_no, (feat, merit) in enumerate(sel.merits.items(), start=1):
                            merits.append({"encoding": encoding, "method": method, "rank": rank_no,
                                           "feature": feat, "merit": merit})
            # Eksploratif: dugaan CFS paper = pemeringkatan korelasi top-10 (k diambil dari paper)
            sel = ranker_selection(data, "Correlation", "topk", k=len(PAPER["CFS"]))
            sel.method, sel.variant = "CFS", "EKSPLORATIF CorrelationAttributeEval top-10"
            rows.append(row(sel, encoding))
            setups["Correlation (eksploratif)"] = sel.setup

    tables = ROOT / "results" / "tables"
    subsets_dir = ROOT / "results" / "subsets"
    subsets_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(tables / "m3_filter_subsets.csv", index=False)
    pd.DataFrame(merits).to_csv(tables / "m3_filter_merits.csv", index=False)
    (subsets_dir / "m3_filter.yaml").write_text(
        "# Subset konfigurasi utama M3: encoding numerik, CFS BestFirst, ranker threshold 0\n"
        + yaml.safe_dump(main_subsets, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (ROOT / "results" / "logs" / "m3_filter.json").write_text(
        json.dumps({"main_configuration": MAIN, "setups": setups}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(df.drop(columns=["fitur_replikasi"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
