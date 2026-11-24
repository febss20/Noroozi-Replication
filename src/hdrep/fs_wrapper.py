"""Delapan metode wrapper feature selection ([P] hal. 6 dan Tabel 4).

Paper tidak melaporkan search, jumlah inner fold, ukuran evaluasi, maupun
hyperparameter classifier di dalam wrapper. Pilihan di sini adalah ASUMSI:
  wrapper NB, DT, KNN, NN, SVM, LR : WrapperSubsetEval + BestFirst (A3),
                                     inner fold 5 dan seed 1 (A6, default Weka),
                                     DT = J48, KNN = IBk k = 1 (A6), NN = MultilayerPerceptron
  forward / backward selection     : WrapperSubsetEval(Logistic) + GreedyStepwise maju/mundur (A5).
                                     Paper menyebutnya "forward and backward regression" ([P] hal. 8).
  alternatif A5                    : stepwise logistic regression berbasis AIC (statsmodels).
"""

from __future__ import annotations

import re

import numpy as np

from .fs_filter import Selection

WRAPPER_CLASSIFIERS = {
    "NB": ("weka.classifiers.bayes.NaiveBayes", None),
    "DecisionTree": ("weka.classifiers.trees.J48", None),
    "KNN": ("weka.classifiers.lazy.IBk", ["-K", "1"]),
    "NN": ("weka.classifiers.functions.MultilayerPerceptron", None),
    "SVM": ("weka.classifiers.functions.SMO", None),
    "LogisticRegression": ("weka.classifiers.functions.Logistic", None),
}
SEARCHES = {
    "BestFirst": ("weka.attributeSelection.BestFirst", None),
    "GreedyStepwise": ("weka.attributeSelection.GreedyStepwise", None),
    "GreedyStepwise backward": ("weka.attributeSelection.GreedyStepwise", ["-B"]),
}


def weka_wrapper(data, method: str, classifier: tuple[str, list[str] | None], search: str,
                 folds: int = 5, seed: int = 1) -> Selection:
    from weka.attribute_selection import ASEvaluation, ASSearch

    from .fs_filter import run_attribute_selection

    cls_name, cls_opts = classifier
    evaluator = ASEvaluation(classname="weka.attributeSelection.WrapperSubsetEval",
                             options=["-B", cls_name, "-F", str(folds), "-R", str(seed), "-T", "0.01"]
                             + (["--"] + cls_opts if cls_opts else []))
    s_name, s_opts = SEARCHES[search]
    srch = ASSearch(classname=s_name, options=s_opts)
    attsel, text = run_attribute_selection(data, evaluator, srch)
    selected = [data.attribute(int(i)).name for i in attsel.selected_attributes if int(i) != data.class_index]
    merit = re.search(r"Merit of best subset found:\s*([-\d.]+)", text)
    evaluated = re.search(r"Total number of subsets evaluated:\s*(\d+)", text)
    sel = Selection(method, f"{search}, inner fold {folds}", selected,
                    setup=f"{evaluator.to_commandline()} | {srch.to_commandline()}")
    sel.merits = {"best_merit": float(merit.group(1)) if merit else float("nan"),
                  "subsets_evaluated": int(evaluated.group(1)) if evaluated else -1}
    return sel


def stepwise_logistic_aic(df, features: list[str], target: str, direction: str) -> list[str]:
    """Stepwise logistic regression dengan kriteria AIC (alternatif A5).

    forward: mulai dari model kosong, tambah fitur yang paling menurunkan AIC.
    backward: mulai dari semua fitur, buang fitur yang paling menurunkan AIC.
    Berhenti saat tidak ada langkah yang menurunkan AIC.
    """
    import statsmodels.api as sm

    y = df[target].to_numpy()

    def aic(cols: list[str]) -> float:
        X = np.ones((len(df), 1)) if not cols else sm.add_constant(df[cols].to_numpy(dtype=float))
        return sm.Logit(y, X).fit(disp=0, maxiter=200).aic

    current = [] if direction == "forward" else list(features)
    best = aic(current)
    while True:
        if direction == "forward":
            candidates = [(aic(current + [f]), f) for f in features if f not in current]
        else:
            candidates = [(aic([c for c in current if c != f]), f) for f in current]
        if not candidates:
            break
        score, feat = min(candidates)
        if score >= best:
            break
        best = score
        current = current + [feat] if direction == "forward" else [c for c in current if c != feat]
    return sorted(current, key=features.index)
