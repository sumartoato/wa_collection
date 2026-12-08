"""Import export core banking (CSV) ke database, dengan validasi.

    python -m scripts.import_core_banking                 # pakai DATABASE_URL di .env
    python -m scripts.import_core_banking --dir data/import

Alur: baca CSV -> normalisasi nomor WA -> validasi -> upsert -> laporan baris ditolak.
Aman dijalankan berulang (idempotent): data yang sama di-update, bukan diduplikasi.
"""
import argparse
import csv
import os
import re
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.store import Store  # noqa: E402


def normalize_wa(raw: str) -> str | None:
    """08xx / +628xx / 628xx -> 628xx. None jika tidak valid."""
    digits = re.sub(r"\D", "", raw or "")
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    return digits if re.fullmatch(r"628\d{8,11}", digits) else None


def run(store: Store, folder: Path) -> dict:
    rejected: list[tuple[str, str, str]] = []
    ok_n = ok_p = 0

    with open(folder / "nasabah.csv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            wa = normalize_wa(r["no_hp"])
            if not r["cif"] or not r["nama"].strip():
                rejected.append(("nasabah.csv", str(i), "cif/nama kosong"))
            elif not wa:
                rejected.append(("nasabah.csv", str(i), f"nomor WA tidak valid: {r['no_hp']}"))
            else:
                store.upsert_nasabah(r["cif"].strip(), r["nama"].strip(), wa)
                ok_n += 1

    with open(folder / "pinjaman.csv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            try:
                angsuran, tunggakan, pokok = int(r["angsuran"]), int(r["tunggakan"]), int(r["sisa_pokok"])
                jt = date.fromisoformat(r["jatuh_tempo"]).isoformat()
            except ValueError as e:
                rejected.append(("pinjaman.csv", str(i), f"format salah: {e}"))
                continue
            if angsuran <= 0 or tunggakan < 0 or pokok < 0:
                rejected.append(("pinjaman.csv", str(i), "nominal tidak valid"))
            elif not store.upsert_pinjaman(r["no_rekening"].strip(), r["cif"].strip(), angsuran, jt, tunggakan, pokok):
                rejected.append(("pinjaman.csv", str(i), f"CIF tidak dikenal: {r['cif']}"))
            else:
                ok_p += 1

    with open(folder / "rejected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "baris", "alasan"])
        w.writerows(rejected)

    summary = {"nasabah_ok": ok_n, "pinjaman_ok": ok_p, "ditolak": len(rejected)}
    store.audit("system", "import_core_banking", summary)
    return {**summary, "rejected": rejected}


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=str(ROOT / "data" / "import"))
    args = p.parse_args()
    url = os.getenv("DATABASE_URL") or os.getenv("DB_PATH", str(ROOT / "data" / "collection.db"))
    result = run(Store(url), Path(args.dir))
    print(f"Database : {'PostgreSQL' if url.startswith('postgres') else 'SQLite'}")
    print(f"Nasabah  : {result['nasabah_ok']} OK")
    print(f"Pinjaman : {result['pinjaman_ok']} OK")
    print(f"Ditolak  : {result['ditolak']} baris (detail di data/import/rejected.csv)")
    for file, line, reason in result["rejected"]:
        print(f"  - {file} baris {line}: {reason}")
