"""M1: mengambil dan memverifikasi dataset Cleveland.

Kriteria selesai (Rencana bagian 7): seluruh assert integritas lulus,
checksum tercatat, dan dua sumber identik.
Keluaran:
  data/raw/processed.cleveland.data (+ .sha256)
  data/processed/cleveland_297.csv
  data/processed/cleveland_297_numeric.arff   (A2 utama)
  data/processed/cleveland_297_nominal.arff   (A2 varian sensitivitas)
  results/logs/m1_data.json
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT, load_config  # noqa: E402
from hdrep.data import (PROCESSED_DIR, RAW_DIR, RAW_FILE, clean_frame, fetch_sources,  # noqa: E402
                        parse_raw, sha256_bytes, to_arff, verify)


def main() -> int:
    cfg = load_config()
    dcfg = cfg["data"]

    sources = fetch_sources(dcfg)
    hashes = {name: sha256_bytes(blob) for name, blob in sources.items()}
    identical = len(set(hashes.values())) == 1
    if not identical:
        raise AssertionError(f"Sumber data tidak identik: {hashes}")

    blob = next(iter(sources.values()))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    RAW_FILE.write_bytes(blob)
    digest = sha256_bytes(blob)
    RAW_FILE.with_name(RAW_FILE.name + ".sha256").write_text(f"{digest}  {RAW_FILE.name}\n", encoding="utf-8")

    df_raw = parse_raw(blob)
    integrity = verify(df_raw, dcfg["expected"])

    df = clean_frame(df_raw)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "cleveland_297.csv", index=False)
    to_arff(df, PROCESSED_DIR / "cleveland_297_numeric.arff", "cleveland_297_numeric")
    to_arff(df, PROCESSED_DIR / "cleveland_297_nominal.arff", "cleveland_297_nominal",
            nominal=cfg["nominal_attributes"])

    report = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {name: dcfg["url_file"] if name == "uci_file" else
                    f"{dcfg['url_zip']}::{dcfg['zip_member']}" if name == "uci_zip" else dcfg["mirror"]
                    for name in sources},
        "sha256": hashes,
        "sources_identical": identical,
        "bytes": len(blob),
        "integrity": integrity,
        "m1_passed": True,
    }
    out = ROOT / "results" / "logs" / "m1_data.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
