"""Tes M5 tanpa JVM: representasi subset dan problem niapy."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hdrep.data import FEATURES  # noqa: E402
from hdrep.fs_evolutionary import (SubsetProblem, code_to_features, features_to_code,  # noqa: E402
                                   mask_to_code, run_algorithm)


def test_code_roundtrip():
    for code in (1, 5, 1234, 2 ** len(FEATURES) - 1):
        assert features_to_code(code_to_features(code)) == code
    assert code_to_features(2 ** len(FEATURES) - 1) == FEATURES


def test_mask_threshold_and_empty_subset():
    table = {mask_to_code([True] + [False] * 12): 80.0}
    sp = SubsetProblem(table, threshold=0.5)
    x = np.array([0.9] + [0.1] * 12)
    assert sp.problem._evaluate(x) == -80.0
    assert sp.problem._evaluate(np.zeros(13)) == 0.0


def test_algorithms_find_known_optimum():
    # Tabel sintetis: optimum unik pada subset {cp, ca, thal}
    target = features_to_code(["cp", "ca", "thal"])
    table = {code: 50.0 - bin(code ^ target).count("1") for code in range(1, 2 ** len(FEATURES))}
    for name in ("GA", "PSO", "ABC"):
        res = run_algorithm(name, table, population=20, iterations=50, seed=1)
        assert res["score"] >= 48.0, (name, res["features"])
        assert res["evaluations"] > 0
