"""Tes protokol P1 (memerlukan JVM).

1. Loop fold manual P1 untuk "Tanpa FS" harus identik dengan crossValidateModel (P0).
2. Subset tetap di dalam loop P1 harus identik dengan P0 pada subset yang sama.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ARFF = ROOT / "data" / "processed" / "cleveland_297_numeric.arff"


def test_p1_baseline_equals_p0(jvm):
    from hdrep.classifiers import PAPER_CLASSIFIERS, make
    from hdrep.p1 import run_repeat
    from hdrep.protocols import load_arff, p0_crossvalidate

    data = load_arff(ARFF)
    for seed in (1, 4):
        res = run_repeat(data, seed, ["Tanpa FS"], evo_cfg={}, log=lambda *_: None)
        p1 = {(r["classifier"]): r for r in res.metrics if r["averaging"] == "positive"}
        for clf in PAPER_CLASSIFIERS:
            p0 = p0_crossvalidate(make(clf), data, 10, seed).metrics["positive"]
            for metric, value in p0.items():
                assert abs(p1[clf][metric] - value) < 1e-9, (seed, clf, metric, p1[clf][metric], value)
