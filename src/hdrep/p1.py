"""Protokol P1: feature selection di dalam setiap fold latih (tanpa kebocoran).

Satu loop fold dipakai bersama oleh semua metode FS dan classifier:
  rand = Random(seed); data.randomize(rand); data.stratify(10)
  untuk fold f: train = data.train_cv(10, f, rand), test = data.test_cv(10, f)
Urutan ini sama dengan crossValidateModel milik Weka, sehingga baris "Tanpa FS"
di P1 harus identik dengan baseline P0 (diuji di tests/test_p1.py).

Setiap metode FS hanya melihat fold latih. Untuk GA, PSO, ABC, fitness SVM
dihitung ulang dari fold latih (inner 10-fold CV, seed 1), bukan dari tabel M5
yang dihitung pada seluruh data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .classifiers import PAPER_CLASSIFIERS, make
from .data import FEATURES
from .fs_evolutionary import code_to_features, mask_to_code, run_algorithm, svm_cv_scores
from .fs_filter import cfs, ranker_selection
from .fs_wrapper import WRAPPER_CLASSIFIERS, weka_wrapper
from .metrics import from_evaluation

ID_ATTR = "__row_id__"
LOGISTIC = ("weka.classifiers.functions.Logistic", None)
FILTER_METHODS = ["CFS", "InfoGain", "GainRatio", "Relief", "SymmetricalUncertainty"]
WRAPPER_METHODS = ["Forward", "Backward", "NB", "DecisionTree", "KNN", "NN", "SVM", "LogisticRegression"]
EVO_METHODS = ["GA", "PSO", "ABC"]
ALL_METHODS = ["Tanpa FS"] + FILTER_METHODS + WRAPPER_METHODS + EVO_METHODS


class LazyFitness:
    """Fitness akurasi SVM pada fold latih, dihitung saat diminta lalu disimpan."""

    def __init__(self, train):
        self.train = train
        self.cache: dict[int, float] = {}

    def get(self, code: int, default: float = 0.0) -> float:
        if not code:
            return default
        if code not in self.cache:
            self.cache[code] = svm_cv_scores(self.train, code)[0]
        return self.cache[code]


def tag_rows(data):
    from weka.core.dataset import Attribute, Instances

    tagged = Instances.copy_instances(data)
    tagged.insert_attribute(Attribute.create_numeric(ID_ATTR), 0)
    for i in range(tagged.num_instances):
        tagged.get_instance(i).set_value(0, float(i))
    tagged.class_index = data.class_index + 1
    return tagged


def strip_id(split):
    from weka.filters import Filter

    rm = Filter(classname="weka.filters.unsupervised.attribute.Remove", options=["-R", "1"])
    rm.inputformat(split)
    out = rm.filter(split)
    out.class_is_last()
    return out


def select(method: str, train, evo_cfg: dict, fitness: LazyFitness | None) -> list[str]:
    if method == "Tanpa FS":
        return list(FEATURES)
    if method == "CFS":
        return cfs(train, "BestFirst").features
    if method in FILTER_METHODS:
        return ranker_selection(train, method, "threshold0").features
    if method == "Forward":
        return weka_wrapper(train, method, LOGISTIC, "GreedyStepwise", folds=5).features
    if method == "Backward":
        return weka_wrapper(train, method, LOGISTIC, "GreedyStepwise backward", folds=5).features
    if method in WRAPPER_CLASSIFIERS:
        return weka_wrapper(train, method, WRAPPER_CLASSIFIERS[method], "BestFirst", folds=5).features
    if method in EVO_METHODS:
        res = run_algorithm(method, fitness, evo_cfg["population"], evo_cfg["iterations"],
                            evo_cfg["seeds"][0], evo_cfg["binary_threshold"])
        return res["features"]
    raise ValueError(method)


@dataclass
class RepeatResult:
    metrics: list[dict] = field(default_factory=list)
    selections: list[dict] = field(default_factory=list)
    predictions: list[dict] = field(default_factory=list)


def run_repeat(data, seed: int, methods: list[str], evo_cfg: dict, folds: int = 10,
               keep_predictions: bool = False, log=print, classifiers: dict | None = None) -> RepeatResult:
    """classifiers: {nama: fungsi tanpa argumen yang mengembalikan Classifier}. Default 7 classifier paper."""
    from weka.classifiers import Evaluation
    from weka.core.classes import Random

    from .protocols import subset_data

    tagged = tag_rows(data)
    rand = Random(seed)
    tagged.randomize(rand)
    tagged.stratify(folds)
    positive = data.class_attribute.index_of("sakit")
    classifiers = classifiers or {name: (lambda n=name: make(n)) for name in PAPER_CLASSIFIERS}
    evals = {(m, c): Evaluation(data) for m in methods for c in classifiers}
    out = RepeatResult()
    for f in range(folds):
        train_t = tagged.train_cv(folds, f, rand)
        test_t = tagged.test_cv(folds, f)
        rows = [int(test_t.get_instance(j).get_value(0)) for j in range(test_t.num_instances)]
        train, test = strip_id(train_t), strip_id(test_t)
        fitness = LazyFitness(train) if any(m in EVO_METHODS for m in methods) else None
        for method in methods:
            feats = select(method, train, evo_cfg, fitness)
            out.selections.append({"repeat": seed, "fold": f, "method": method, "n_features": len(feats),
                                   "features": " ".join(feats)})
            tr, te = subset_data(train, feats), subset_data(test, feats)
            for clf, factory in classifiers.items():
                model = factory()
                model.build_classifier(tr)
                evl = evals[(method, clf)]
                evl.test_model(model, te)   # sama dengan evaluateModel di dalam crossValidateModel
                if keep_predictions:
                    preds = list(evl.jobject.predictions())[-te.num_instances:]
                    for row, p in zip(rows, preds):
                        out.predictions.append({"repeat": seed, "method": method, "classifier": clf, "row": row,
                                                "actual": int(p.actual()), "predicted": int(p.predicted()),
                                                "prob_sakit": float(p.distribution()[positive])})
        log(f"seed {seed} fold {f + 1}/{folds} selesai")
    for (method, clf), evl in evals.items():
        m = from_evaluation(evl, positive)
        for avg, vals in m.items():
            out.metrics.append({"repeat": seed, "method": method, "classifier": clf, "averaging": avg, **vals})
    return out
