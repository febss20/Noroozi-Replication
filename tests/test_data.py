"""Tes integritas M1. Jalankan setelah scripts/01_data.py.

Angka pembanding adalah FAKTA dari paper ([P] hal. 5, 6, 8).
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hdrep import load_config  # noqa: E402
from hdrep.data import FEATURES, RAW_FILE, load_clean, parse_raw, verify  # noqa: E402

EXPECTED = load_config()["data"]["expected"]


def test_raw_checksum_matches_recorded():
    recorded = RAW_FILE.with_name(RAW_FILE.name + ".sha256").read_text().split()[0]
    assert hashlib.sha256(RAW_FILE.read_bytes()).hexdigest() == recorded


def test_raw_integrity_matches_paper():
    report = verify(parse_raw(RAW_FILE.read_bytes()), EXPECTED)
    assert report["missing_by_column"] == {"ca": 4, "thal": 2}


def test_clean_csv():
    df = load_clean()
    assert len(df) == EXPECTED["rows_clean"]
    assert df.isna().sum().sum() == 0
    assert (df["target"] == 0).sum() == EXPECTED["healthy"]
    assert (df["target"] == 1).sum() == EXPECTED["sick"]
    assert ((df["num"] > 0).astype(int) == df["target"]).all()


def test_arff_files():
    for variant in ("numeric", "nominal"):
        text = (ROOT / "data" / "processed" / f"cleveland_297_{variant}.arff").read_text()
        header, body = text.split("@data")
        rows = [line for line in body.strip().splitlines() if line]
        assert len(rows) == EXPECTED["rows_clean"]
        assert header.count("@attribute") == len(FEATURES) + 1
        assert sum(r.endswith(",sakit") for r in rows) == EXPECTED["sick"]
