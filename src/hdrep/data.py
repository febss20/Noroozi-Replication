"""Pengambilan, verifikasi, dan ekspor dataset Cleveland Heart Disease.

FAKTA dari paper ([P] hal. 5, 6, 8): 303 record, 6 record missing dibuang,
tersisa 297 record (160 sehat, 137 sakit). Aturan binarisasi target tidak
ditulis paper, sehingga num > 0 = sakit adalah ASUMSI A1.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import ROOT

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = COLUMNS[:-1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_FILE = RAW_DIR / "processed.cleveland.data"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "hdrep-replication/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_sources(cfg: dict) -> dict[str, bytes]:
    """Mengambil file dari dua sumber UCI (file langsung dan arsip zip).

    Mirror GitHub selalu dicoba sebagai pembanding. Kegagalan mirror tidak
    menghentikan proses selama minimal satu sumber UCI berhasil.
    """
    sources: dict[str, bytes] = {}
    errors: dict[str, str] = {}
    try:
        sources["uci_file"] = fetch(cfg["url_file"])
    except Exception as exc:  # noqa: BLE001
        errors["uci_file"] = repr(exc)
    try:
        with zipfile.ZipFile(io.BytesIO(fetch(cfg["url_zip"]))) as zf:
            sources["uci_zip"] = zf.read(cfg["zip_member"])
    except Exception as exc:  # noqa: BLE001
        errors["uci_zip"] = repr(exc)
    try:
        sources["mirror"] = fetch(cfg["mirror"])
    except Exception as exc:  # noqa: BLE001
        errors["mirror"] = repr(exc)
    if not sources:
        raise RuntimeError(f"Semua sumber data gagal: {errors}")
    return sources


def parse_raw(data: bytes) -> pd.DataFrame:
    """Membaca file mentah. Nilai '?' dibiarkan sebagai NaN."""
    return pd.read_csv(io.BytesIO(data), header=None, names=COLUMNS, na_values="?")


def verify(df_raw: pd.DataFrame, expected: dict) -> dict:
    """Memeriksa integritas data terhadap angka di paper. Gagal = AssertionError."""
    missing_mask = df_raw.isna().any(axis=1)
    clean = df_raw.loc[~missing_mask]
    target = (clean["num"] > 0).astype(int)
    report = {
        "rows_raw": int(len(df_raw)),
        "columns": int(df_raw.shape[1]),
        "rows_with_missing": int(missing_mask.sum()),
        "missing_by_column": {c: int(n) for c, n in df_raw.isna().sum().items() if n > 0},
        "rows_clean": int(len(clean)),
        "healthy": int((target == 0).sum()),
        "sick": int((target == 1).sum()),
        "num_distribution": {int(k): int(v) for k, v in clean["num"].value_counts().sort_index().items()},
    }
    assert report["rows_raw"] == expected["rows_raw"], report
    assert report["columns"] == len(COLUMNS), report
    assert report["rows_with_missing"] == expected["rows_with_missing"], report
    assert report["rows_clean"] == expected["rows_clean"], report
    assert report["healthy"] == expected["healthy"], report
    assert report["sick"] == expected["sick"], report
    return report


def clean_frame(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Membuang baris missing dan membuat label biner (A1)."""
    df = df_raw.dropna().reset_index(drop=True).copy()
    df["target"] = (df["num"] > 0).astype(int)
    return df


def to_arff(df: pd.DataFrame, path: Path, relation: str, nominal: list[str] | None = None) -> None:
    """Menulis ARFF untuk Weka. Kelas: {sehat, sakit}. Kolom num tidak ikut."""
    nominal = nominal or []
    lines = [f"@relation {relation}", ""]
    for col in FEATURES:
        if col in nominal:
            values = sorted(df[col].unique())
            lines.append(f"@attribute {col} {{{','.join(_fmt(v) for v in values)}}}")
        else:
            lines.append(f"@attribute {col} numeric")
    lines.append("@attribute class {sehat,sakit}")
    lines += ["", "@data"]
    for _, row in df.iterrows():
        vals = [_fmt(row[c]) for c in FEATURES]
        vals.append("sakit" if row["target"] == 1 else "sehat")
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(v) -> str:
    f = float(v)
    return str(int(f)) if f.is_integer() else repr(f)


def load_clean(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Memuat data bersih 297 baris yang sudah diekspor oleh scripts/01_data.py."""
    return pd.read_csv(processed_dir / "cleveland_297.csv")
