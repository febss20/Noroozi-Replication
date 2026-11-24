"""Protokol evaluasi.

P0 (setia pada paper): 10-fold CV memakai crossValidateModel milik Weka
dengan seed tertentu (ASUMSI A11: seed 1 = default Weka).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .metrics import from_evaluation


@dataclass
class CVResult:
    metrics: dict
    predictions: list[dict] = field(default_factory=list)
    build_seconds: float = 0.0


def load_arff(path):
    from weka.core.converters import Loader

    data = Loader(classname="weka.core.converters.ArffLoader").load_file(str(path))
    data.class_is_last()
    return data


def fold_order(data, folds: int, seed: int) -> list[int]:
    """Urutan indeks asli instance sesuai urutan prediksi crossValidateModel.

    crossValidateModel menyalin data, memanggil randomize(Random(seed)) lalu
    stratify(folds), dan mengevaluasi testCV(folds, i) secara berurutan.
    Proses yang sama dijalankan pada salinan berisi kolom ID tambahan.
    Randomize dan stratify hanya bergantung pada jumlah instance, nilai kelas,
    dan urutan Random, jadi permutasinya identik.
    """
    from weka.core.classes import Random
    from weka.core.dataset import Attribute, Instances

    tagged = Instances.copy_instances(data)
    tagged.insert_attribute(Attribute.create_numeric("__row_id__"), 0)
    for i in range(tagged.num_instances):
        tagged.get_instance(i).set_value(0, float(i))
    tagged.class_index = data.class_index + 1
    tagged.randomize(Random(seed))
    tagged.stratify(folds)
    order: list[int] = []
    for f in range(folds):
        test = tagged.test_cv(folds, f)
        order += [int(test.get_instance(j).get_value(0)) for j in range(test.num_instances)]
    return order


def p0_crossvalidate(classifier, data, folds: int = 10, seed: int = 1, with_predictions: bool = False) -> CVResult:
    from weka.classifiers import Classifier, Evaluation
    from weka.core.classes import Random

    positive = data.class_attribute.index_of("sakit")
    evl = Evaluation(data)
    evl.crossvalidate_model(classifier, data, folds, Random(seed))
    result = CVResult(metrics=from_evaluation(evl, positive))

    full = Classifier.make_copy(classifier)
    t0 = time.perf_counter()
    full.build_classifier(data)
    result.build_seconds = time.perf_counter() - t0

    if with_predictions:
        order = fold_order(data, folds, seed)
        preds = evl.predictions
        assert len(preds) == len(order) == data.num_instances
        for row, p in zip(order, preds):
            actual = int(data.get_instance(row).get_value(data.class_index))
            assert actual == int(p.actual), "Pemetaan prediksi ke instance tidak cocok"
            result.predictions.append({
                "row": row,
                "actual": actual,
                "predicted": int(p.predicted),
                "prob_sakit": float(p.distribution[positive]),
            })
    return result


def subset_data(data, features: list[str]):
    """Salinan data yang hanya berisi fitur terpilih ditambah atribut kelas."""
    from weka.filters import Filter

    names = [data.attribute(i).name for i in range(data.num_attributes)]
    keep = [str(names.index(f) + 1) for f in features] + [str(data.class_index + 1)]
    remove = Filter(classname="weka.filters.unsupervised.attribute.Remove", options=["-V", "-R", ",".join(keep)])
    remove.inputformat(data)
    out = remove.filter(data)
    out.class_is_last()
    return out
