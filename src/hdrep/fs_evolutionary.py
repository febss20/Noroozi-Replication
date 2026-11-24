"""GA, PSO, dan ABC untuk feature selection dengan fitness SVM ([P] hal. 7, Tabel 4).

FAKTA dari paper: algoritma evolusioner dijalankan di MATLAB 2019b dengan fitness
berbasis SVM. Teks menyebut "precision + SVM" ([P] hal. 6), Tabel 4 menyebut
"accuracy + SVM" ([P] hal. 8). Parameter populasi, iterasi, dan representasi
tidak dilaporkan.

ASUMSI:
  A7  fitness utama = akurasi 10-fold CV SMO (default Weka), varian = precision kelas sakit
  A8  populasi 20, iterasi 50, ambang biner 0,5, seed 1 sampai 5,
      parameter lain = default niapy 2.7.1
  A11 fold CV fitness memakai seed 1

Karena hanya ada 2^13 - 1 = 8.191 subset tidak kosong, fitness semua subset
dihitung sekali (scripts/05a_fitness_table.py) lalu dibaca dari tabel. Ini juga
memberi optimum global sebagai pembanding hasil metaheuristik.
"""

from __future__ import annotations

import numpy as np

from .data import FEATURES

N_FEATURES = len(FEATURES)


def mask_to_code(mask) -> int:
    """Subset sebagai bilangan bulat: bit i = fitur FEATURES[i]."""
    return int(sum(1 << i for i, on in enumerate(mask) if on))


def code_to_features(code: int) -> list[str]:
    return [f for i, f in enumerate(FEATURES) if code >> i & 1]


def features_to_code(features: list[str]) -> int:
    return mask_to_code([f in features for f in FEATURES])


def svm_cv_scores(data, code: int, folds: int = 10, seed: int = 1) -> tuple[float, float]:
    """Akurasi dan precision kelas sakit (%) dari 10-fold CV SMO pada subset fitur."""
    from weka.classifiers import Classifier, Evaluation
    from weka.core.classes import Random
    from weka.filters import Filter

    keep = [str(i + 1) for i in range(N_FEATURES) if code >> i & 1] + [str(data.class_index + 1)]
    remove = Filter(classname="weka.filters.unsupervised.attribute.Remove", options=["-V", "-R", ",".join(keep)])
    remove.inputformat(data)
    subset = remove.filter(data)
    subset.class_is_last()
    evl = Evaluation(subset)
    evl.crossvalidate_model(Classifier(classname="weka.classifiers.functions.SMO"), subset, folds, Random(seed))
    positive = subset.class_attribute.index_of("sakit")
    return evl.percent_correct, 100 * evl.precision(positive)


class SubsetProblem:
    """Problem niapy: vektor kontinu [0, 1]^13, fitur aktif bila nilai > ambang.

    niapy meminimalkan, jadi nilai yang dikembalikan adalah -skor.
    Subset kosong diberi skor 0.
    """

    def __init__(self, table: dict[int, float], threshold: float = 0.5):
        from niapy.problems import Problem

        outer = self

        class _P(Problem):
            def __init__(self):
                super().__init__(dimension=N_FEATURES, lower=0.0, upper=1.0)

            def _evaluate(self, x):
                code = mask_to_code(np.asarray(x) > outer.threshold)
                outer.evaluations += 1
                outer.visited.add(code)
                return -outer.table.get(code, 0.0) if code else 0.0

        self.table = table
        self.threshold = threshold
        self.evaluations = 0
        self.visited: set[int] = set()
        self.problem = _P()


ALGORITHMS = {
    "GA": "GeneticAlgorithm",
    "PSO": "ParticleSwarmOptimization",
    "ABC": "ArtificialBeeColonyAlgorithm",
}


def run_algorithm(name: str, table: dict[int, float], population: int, iterations: int, seed: int,
                  threshold: float = 0.5) -> dict:
    from niapy import algorithms
    from niapy.task import Task

    algo_cls = getattr(algorithms.basic, ALGORITHMS[name])
    algo = algo_cls(population_size=population, seed=seed)
    sp = SubsetProblem(table, threshold)
    task = Task(problem=sp.problem, max_iters=iterations)
    best_x, best_f = algo.run(task)
    code = mask_to_code(np.asarray(best_x) > threshold)
    return {
        "algorithm": name, "seed": seed, "population": population, "iterations": iterations,
        "code": code, "features": code_to_features(code), "score": -float(best_f),
        "evaluations": sp.evaluations, "unique_subsets": len(sp.visited),
        "parameters": {k: (v if isinstance(v, (int, float, str, bool)) else repr(v))
                       for k, v in algo.get_parameters().items()},
    }
