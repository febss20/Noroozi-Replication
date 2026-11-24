"""M8 langkah 1: 5x2 CV untuk tujuh klaim Tabel 6 paper (Dietterich, 1998).

Untuk ulangan i = 1..5: Random(i), randomize, stratify(2), lalu dua fold.
Model A = classifier + FS, model B = classifier yang sama tanpa FS.
Versi:
  subset_paper  subset tetap dari Tabel 4 paper (setara protokol paper, P0)
  fs_dalam_fold FS dijalankan pada setengah data latih (setara P1).
                Wrapper NN dikecualikan karena terlalu lambat.
Selisih yang dicatat = metrik A - metrik B (positif = FS lebih baik).

Keluaran: results/tables/m8_5x2cv_folds.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT, load_config  # noqa: E402
from hdrep.classifiers import make  # noqa: E402
from hdrep.data import FEATURES  # noqa: E402
from hdrep.jvm import weka_jvm  # noqa: E402
from hdrep.metrics import from_evaluation  # noqa: E402
from hdrep.p1 import LazyFitness, select  # noqa: E402
from hdrep.protocols import load_arff, subset_data  # noqa: E402

CLAIMS = [  # (metrik, classifier, metode FS)
    ("accuracy", "SVM", "CFS"), ("accuracy", "SVM", "InfoGain"),
    ("sensitivity", "MLP", "GA"), ("specificity", "SVM", "NB"),
    ("precision", "SVM", "CFS"), ("f_measure", "SVM", "CFS"),
    ("roc_area", "BayesNet", "LogisticRegression"), ("prc_area", "BayesNet", "NN"),
]
GROUP = {"CFS": "filter", "InfoGain": "filter", "GA": "evolutionary", "NB": "wrapper",
         "LogisticRegression": "wrapper", "NN": "wrapper"}


def evaluate(clf: str, train, test, feats: list[str]) -> dict:
    from weka.classifiers import Evaluation

    tr, te = subset_data(train, feats), subset_data(test, feats)
    model = make(clf)
    model.build_classifier(tr)
    evl = Evaluation(tr)
    evl.test_model(model, te)
    return from_evaluation(evl, te.class_attribute.index_of("sakit"))["positive"]


def main() -> int:
    cfg = load_config()
    paper = yaml.safe_load((ROOT / "config" / "paper_table4.yaml").read_text(encoding="utf-8"))
    rows = []
    t0 = time.perf_counter()
    with weka_jvm():
        from weka.core.classes import Random
        from weka.core.dataset import Instances

        data = load_arff(ROOT / "data" / "processed" / "cleveland_297_numeric.arff")
        for rep in range(1, 6):
            rand = Random(rep)
            d = Instances.copy_instances(data)
            d.randomize(rand)
            d.stratify(2)
            for fold in range(2):
                train, test = d.train_cv(2, fold, rand), d.test_cv(2, fold)
                fitness = LazyFitness(train)
                baseline = {}
                for metric, clf, method in CLAIMS:
                    if clf not in baseline:
                        baseline[clf] = evaluate(clf, train, test, list(FEATURES))
                    versions = {"subset_paper": paper[GROUP[method]][method]}
                    if method != "NN":
                        versions["fs_dalam_fold"] = select(method, train, cfg["evolutionary"], fitness)
                    for version, feats in versions.items():
                        a = evaluate(clf, train, test, feats)
                        rows.append({"metrik": metric, "classifier": clf, "metode_fs": method, "versi": version,
                                     "ulangan": rep, "fold": fold, "n_fitur": len(feats), "fitur": " ".join(feats),
                                     "nilai_fs": a[metric], "nilai_tanpa_fs": baseline[clf][metric],
                                     "selisih": a[metric] - baseline[clf][metric]})
                print(f"ulangan {rep} fold {fold} selesai, {time.perf_counter() - t0:.0f} detik", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "m8_5x2cv_folds.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
