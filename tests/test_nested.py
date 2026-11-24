"""Tes M7b (memerlukan JVM): fold luar nested CV identik dengan fold P0/P1."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ARFF = ROOT / "data" / "processed" / "cleveland_297_numeric.arff"


def test_outer_folds_match_p0_order(jvm):
    from hdrep.nested import outer_split
    from hdrep.protocols import fold_order, load_arff

    data = load_arff(ARFF)
    for seed in (1, 3):
        rows = []
        for f in range(10):
            train, test, test_rows = outer_split(data, seed, f)
            assert train.num_instances + test.num_instances == data.num_instances
            assert train.num_attributes == data.num_attributes
            rows += test_rows
        assert rows == fold_order(data, 10, seed)
