"""M5 langkah 2: GA, PSO, ABC dengan fitness SVM, membaca tabel dari 05a_fitness_table.py.

Konfigurasi utama (ASUMSI A7, A8): fitness akurasi, populasi 20, iterasi 50,
ambang biner 0,5, seed 1 sampai 5. Varian: fitness precision kelas sakit, serta
grid populasi {20, 40} x iterasi {50, 100} untuk fitness akurasi.
Subset utama untuk M6 = seed 1 pada konfigurasi utama (ditetapkan sebelum eksperimen).

Keluaran:
  results/tables/m5_evolutionary_runs.csv      semua run
  results/tables/m5_feature_frequency.csv      frekuensi fitur antar seed, konfigurasi utama
  results/tables/m5_global_optimum.csv         subset dengan akurasi dan precision tertinggi
  results/tables/m5_paper_subsets_fitness.csv  fitness subset Tabel 4 paper
  results/subsets/m5_evolutionary.yaml         subset utama untuk M6
  results/logs/m5_evolutionary.json            parameter niapy yang dipakai
"""

import itertools
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT, load_config  # noqa: E402
from hdrep.data import FEATURES  # noqa: E402
from hdrep.fs_evolutionary import ALGORITHMS, features_to_code, run_algorithm  # noqa: E402
from hdrep.fs_filter import jaccard  # noqa: E402

PAPER_ALL = yaml.safe_load((ROOT / "config" / "paper_table4.yaml").read_text(encoding="utf-8"))
PAPER = PAPER_ALL["evolutionary"]


def rank_of(score: float, values: pd.Series) -> int:
    """Peringkat 1 = terbaik. Subset dengan skor sama mendapat peringkat yang sama."""
    return int((values > score + 1e-9).sum()) + 1


def main() -> int:
    cfg = load_config()["evolutionary"]
    seeds, pop, iters, thr = cfg["seeds"], cfg["population"], cfg["iterations"], cfg["binary_threshold"]
    table = pd.read_csv(ROOT / "results" / "tables" / "m5_fitness_table.csv")
    lookup = {m: dict(zip(table.code, table[m])) for m in ("accuracy", "precision")}

    configs = [("accuracy", pop, iters), ("precision", pop, iters)]
    configs += [("accuracy", p, i) for p, i in itertools.product((20, 40), (50, 100)) if (p, i) != (pop, iters)]

    rows, params = [], {}
    for fitness, p, i in configs:
        for name in ALGORITHMS:
            for seed in seeds:
                res = run_algorithm(name, lookup[fitness], p, i, seed, thr)
                params[f"{name}, populasi {p}"] = res.pop("parameters")
                feats = res["features"]
                res.update({
                    "fitness": fitness, "utama": fitness == "accuracy" and (p, i) == (pop, iters),
                    "n_features": len(feats), "features": " ".join(feats),
                    "accuracy": lookup["accuracy"][res["code"]], "precision": lookup["precision"][res["code"]],
                    "rank_global": rank_of(res["score"], table[fitness]),
                    "gap_to_optimum": table[fitness].max() - res["score"],
                    "n_paper": len(PAPER[name]), "jaccard": round(jaccard(feats, PAPER[name]), 3),
                    "sama_persis": set(feats) == set(PAPER[name]),
                })
                rows.append(res)
    runs = pd.DataFrame(rows).drop(columns=["code"])
    cols = ["algorithm", "fitness", "utama", "population", "iterations", "seed", "n_features", "n_paper", "jaccard",
            "sama_persis", "score", "rank_global", "gap_to_optimum", "accuracy", "precision", "evaluations",
            "unique_subsets", "features"]
    runs = runs[cols]
    tables = ROOT / "results" / "tables"
    runs.to_csv(tables / "m5_evolutionary_runs.csv", index=False)

    main_runs = runs[runs.utama]
    freq = []
    for name, g in main_runs.groupby("algorithm", sort=False):
        for f in FEATURES:
            freq.append({"algorithm": name, "feature": f, "seeds_selected": int(g.features.str.split().apply(lambda s: f in s).sum()),
                         "in_paper": f in PAPER[name]})
    pd.DataFrame(freq).to_csv(tables / "m5_feature_frequency.csv", index=False)

    best = []
    for metric in ("accuracy", "precision"):
        top = table[table[metric] >= table[metric].max() - 1e-9]
        for _, r in top.iterrows():
            best.append({"metric": metric, "value": r[metric], "n_features": r.n_features, "features": r.features,
                         "accuracy": r.accuracy, "precision": r.precision})
    pd.DataFrame(best).to_csv(tables / "m5_global_optimum.csv", index=False)

    paper_rows = []
    for group in ("filter", "wrapper", "evolutionary"):
        for method, feats in PAPER_ALL[group].items():
            code = features_to_code(feats)
            paper_rows.append({"group": group, "method": method, "n_features": len(feats),
                               "accuracy": lookup["accuracy"][code], "precision": lookup["precision"][code],
                               "rank_accuracy": rank_of(lookup["accuracy"][code], table.accuracy),
                               "features": " ".join(feats)})
    paper_rows.append({"group": "baseline", "method": "semua 13 fitur", "n_features": len(FEATURES),
                       "accuracy": lookup["accuracy"][features_to_code(FEATURES)],
                       "precision": lookup["precision"][features_to_code(FEATURES)],
                       "rank_accuracy": rank_of(lookup["accuracy"][features_to_code(FEATURES)], table.accuracy),
                       "features": " ".join(FEATURES)})
    pd.DataFrame(paper_rows).to_csv(tables / "m5_paper_subsets_fitness.csv", index=False)

    main_subsets = {name: g[g.seed == seeds[0]].features.iloc[0].split()
                    for name, g in main_runs.groupby("algorithm", sort=False)}
    (ROOT / "results" / "subsets" / "m5_evolutionary.yaml").write_text(
        f"# Subset utama M5: fitness akurasi, populasi {pop}, iterasi {iters}, seed {seeds[0]}\n"
        + yaml.safe_dump(main_subsets, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (ROOT / "results" / "logs" / "m5_evolutionary.json").write_text(
        json.dumps({"niapy_parameters": params, "binary_threshold": thr, "configs": configs,
                    "fitness_table_rows": len(table)}, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8")

    pd.set_option("display.width", 250)
    print(main_runs.drop(columns=["features", "utama"]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
