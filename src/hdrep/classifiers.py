"""Tujuh classifier yang dipakai paper ([P] hal. 7).

Hyperparameter memakai default Weka 3.9.7 karena paper tidak melaporkannya
(ASUMSI A9). Opsi yang benar-benar dipakai dicatat lewat to_commandline().
Paper menulis "multivariate linear model (MLM)" di metode, tetapi "MLP" di hasil.
Replikasi memakai MultilayerPerceptron sesuai bagian hasil.
"""

from __future__ import annotations

PAPER_CLASSIFIERS: dict[str, str] = {
    "BayesNet": "weka.classifiers.bayes.BayesNet",
    "NaiveBayes": "weka.classifiers.bayes.NaiveBayes",
    "MLP": "weka.classifiers.functions.MultilayerPerceptron",
    "SVM": "weka.classifiers.functions.SMO",
    "LogitBoost": "weka.classifiers.meta.LogitBoost",
    "J48": "weka.classifiers.trees.J48",
    "RandomForest": "weka.classifiers.trees.RandomForest",
}


def make(name: str, options: list[str] | None = None):
    from weka.classifiers import Classifier

    cls = Classifier(classname=PAPER_CLASSIFIERS[name])
    if options:
        cls.options = options
    return cls


def describe(cls) -> str:
    return cls.to_commandline()
