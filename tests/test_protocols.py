"""Tes protokol P0 (memerlukan JVM).

Memastikan fold_order() memetakan urutan prediksi crossValidateModel ke
indeks baris asli dengan benar. Ke-297 vektor fitur unik, sehingga kecocokan
nilai fitur per posisi adalah bukti pemetaan yang kuat.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ARFF = ROOT / "data" / "processed" / "cleveland_297_numeric.arff"


def test_fold_order_matches_weka_crossvalidation(jvm):
    from weka.classifiers import Classifier, Evaluation
    from weka.core.classes import Random

    from hdrep.protocols import fold_order, load_arff, p0_crossvalidate

    data = load_arff(ARFF)
    for seed in (1, 7):
        order = fold_order(data, 10, seed)
        assert sorted(order) == list(range(data.num_instances))

        # Ulangi langkah internal crossValidateModel tanpa kolom ID
        rand = Random(seed)
        copy = data.copy_instances(data)
        copy.randomize(rand)
        copy.stratify(10)
        manual_preds, pos = [], 0
        for f in range(10):
            train = copy.train_cv(10, f, rand)
            test = copy.test_cv(10, f)
            cls = Classifier(classname="weka.classifiers.trees.J48")
            cls.build_classifier(train)
            for j in range(test.num_instances):
                inst = test.get_instance(j)
                original = data.get_instance(order[pos])
                assert list(inst.values) == list(original.values)
                manual_preds.append(int(cls.classify_instance(inst)))
                pos += 1

        res = p0_crossvalidate(Classifier(classname="weka.classifiers.trees.J48"), data, 10, seed,
                               with_predictions=True)
        assert [p["predicted"] for p in res.predictions] == manual_preds


def test_subset_data_matches_m5_fitness_table(jvm):
    import pandas as pd
    import yaml
    from weka.classifiers import Classifier

    from hdrep.fs_evolutionary import features_to_code
    from hdrep.protocols import load_arff, p0_crossvalidate, subset_data

    table = pd.read_csv(ROOT / "results" / "tables" / "m5_fitness_table.csv").set_index("code")
    paper = yaml.safe_load((ROOT / "config" / "paper_table4.yaml").read_text(encoding="utf-8"))
    data = load_arff(ARFF)
    for feats in (paper["filter"]["CFS"], paper["evolutionary"]["ABC"]):
        sub = subset_data(data, feats)
        assert [sub.attribute(i).name for i in range(sub.num_attributes - 1)] == \
            [f for f in [data.attribute(i).name for i in range(13)] if f in feats]
        acc = p0_crossvalidate(Classifier(classname="weka.classifiers.functions.SMO"), sub, 10, 1).metrics["positive"]["accuracy"]
        assert abs(acc - table.loc[features_to_code(feats), "accuracy"]) < 1e-9
