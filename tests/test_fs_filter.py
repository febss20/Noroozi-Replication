"""Tes regresi M3 (memerlukan JVM): subset yang sama persis dengan Tabel 4 paper."""

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PAPER = yaml.safe_load((ROOT / "config" / "paper_table4.yaml").read_text(encoding="utf-8"))["filter"]


@pytest.fixture(scope="module")
def data(jvm):
    from hdrep.protocols import load_arff

    return {enc: load_arff(ROOT / "data" / "processed" / f"cleveland_297_{enc}.arff")
            for enc in ("numeric", "nominal")}


def test_infogain_positive_rule_matches_paper(data):
    from hdrep.fs_filter import ranker_selection

    assert set(ranker_selection(data["numeric"], "InfoGain", "threshold0").features) == set(PAPER["InfoGain"])


def test_symmetrical_uncertainty_matches_paper(data):
    from hdrep.fs_filter import ranker_selection

    sel = ranker_selection(data["numeric"], "SymmetricalUncertainty", "threshold0")
    assert set(sel.features) == set(PAPER["SymmetricalUncertainty"])


def test_cfs_weka_selects_seven_features(data):
    from hdrep.fs_filter import cfs

    assert cfs(data["numeric"]).features == ["cp", "restecg", "thalach", "exang", "oldpeak", "ca", "thal"]
