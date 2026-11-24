"""Tes M4 (memerlukan JVM).

Regresi untuk bug yang ditemukan saat M4: di python-weka-wrapper3, evaluator()
dan search() pada AttributeSelection adalah method. Assignment membuat Weka
diam-diam memakai default CfsSubsetEval + GreedyStepwise.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def data(jvm):
    from hdrep.protocols import load_arff

    return load_arff(ROOT / "data" / "processed" / "cleveland_297_numeric.arff")


def test_wrapper_really_uses_wrapper_evaluator(data):
    from hdrep.fs_wrapper import WRAPPER_CLASSIFIERS, weka_wrapper

    # BestFirst mencetak jumlah subset yang dievaluasi, GreedyStepwise tidak (nilai -1)
    sel = weka_wrapper(data, "NB", WRAPPER_CLASSIFIERS["NB"], "BestFirst", folds=5)
    assert sel.merits["subsets_evaluated"] > 0
    assert "Wrapper Subset Evaluator" in sel.setup or "WrapperSubsetEval" in sel.setup


def test_marker_check_rejects_wrong_evaluator(data):
    from weka.attribute_selection import ASEvaluation, ASSearch

    from hdrep.fs_filter import _MARKERS, run_attribute_selection

    attsel, text = run_attribute_selection(
        data, ASEvaluation(classname="weka.attributeSelection.CfsSubsetEval"),
        ASSearch(classname="weka.attributeSelection.BestFirst"))
    assert _MARKERS["weka.attributeSelection.CfsSubsetEval"] in text
    assert _MARKERS["weka.attributeSelection.BestFirst"] in text


def test_stepwise_aic_runs():
    from hdrep.data import FEATURES, load_clean
    from hdrep.fs_wrapper import stepwise_logistic_aic

    df = load_clean()
    forward = stepwise_logistic_aic(df, FEATURES, "target", "forward")
    backward = stepwise_logistic_aic(df, FEATURES, "target", "backward")
    assert 0 < len(forward) <= len(FEATURES)
    assert 0 < len(backward) <= len(FEATURES)
    assert isinstance(df, pd.DataFrame)
