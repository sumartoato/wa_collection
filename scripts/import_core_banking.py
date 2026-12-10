"""Import export core banking (CSV) ke database, dengan validasi.

    python -m scripts.import_core_banking                 # pakai DATABASE_URL di .env
    python -m scripts.import_core_banking --dir data/import

Alur: baca CSV -> normalisasi nomor WA -> validasi -> upsert -> laporan baris ditolak.
Aman dijalankan berulang (idempotent): data yang sama di-update, bukan diduplikasi.
"""
import argparse
import csv
import logging
import os
import re
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.errors import AppError, DatabaseError  # noqa: E402
from app.logging_setup import setup_logging  # noqa: E402
from app.store import Store  # noqa: E402

log = logging.getLogger("import")
NASABAH_COLS = {"cif", "nama", "no_hp"}
PINJAMAN_COLS = {"no_rekening", "cif", "angsuran", "jatuh_tempo", "tunggakan", "sisa_pokok"}


class ImportFileError(AppError):
    code = "import_file_error"


def _read_csv(path: Path, required: set[str]):
    """Generator baris CSV (nomor baris, dict). File hilang / kolom kurang / encoding salah -> ImportFileError."""
    try:
        f = open(path, encoding="utf-8-sig", newline="")
    except OSError as e:
        raise ImportFileError(f"tidak bisa membuka {path}: {e.strerror or e}") from e
    with f:
        try:
            reader = csv.DictReader(f)
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ImportFileError(f"{path.name}: kolom wajib tidak ada: {', '.join(sorted(missing))}")
            for i, r in enumerate(reader, start=2):
                yield i, {k: (v or "") for k, v in r.items() if k is not None}
        except UnicodeDecodeError as e:
            raise ImportFileError(f"{path.name}: bukan file UTF-8") from e
        except csv.Error as e:
            raise ImportFileError(f"{path.name}: format CSV rusak di baris {reader.line_num}: {e}") from e


def normalize_wa(raw: str) -> str | None:
    """08xx / +628xx / 628xx -> 628xx. None jika tidak valid."""
    digits = re.sub(r"\D", "", raw or "")
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    return digits if re.fullmatch(r"628\d{8,11}", digits) else None


def run(store: Store, folder: Path) -> dict:
    """Import nasabah lalu pinjaman. Baris yang tidak valid ATAU gagal disimpan (constraint DB, mis. nomor WA
    sudah dipakai CIF lain) ditolak per baris dan dilaporkan; file yang tidak bisa dibaca menghentikan import.
    Koneksi database putus di tengah jalan (DatabaseError berturut-turut) juga menghentikan import."""
    rejected: list[tuple[str, str, str]] = []
    ok_n = ok_p = 0
    log.info("import core banking dimulai dari %s", folder)

    def db_reject(file: str, line: int, e: DatabaseError) -> None:
        log.warning("%s baris %d gagal disimpan: %s", file, line, e.message)
        rejected.append((file, str(line), f"gagal disimpan: {e.message}"))
        if not store.ping():  # bukan masalah data, tetapi database-nya mati: hentikan
            raise e

    for i, r in _read_csv(folder / "nasabah.csv", NASABAH_COLS):
        wa = normalize_wa(r["no_hp"])
        if not r["cif"].strip() or not r["nama"].strip():
            rejected.append(("nasabah.csv", str(i), "cif/nama kosong"))
        elif not wa:
            rejected.append(("nasabah.csv", str(i), f"nomor WA tidak valid: {r['no_hp']}"))
        else:
            try:
                store.upsert_nasabah(r["cif"].strip(), r["nama"].strip(), wa)
                ok_n += 1
            except DatabaseError as e:
                db_reject("nasabah.csv", i, e)

    for i, r in _read_csv(folder / "pinjaman.csv", PINJAMAN_COLS):
        try:
            angsuran, tunggakan, pokok = int(r["angsuran"]), int(r["tunggakan"]), int(r["sisa_pokok"])
            jt = date.fromisoformat(r["jatuh_tempo"]).isoformat()
        except ValueError as e:
            rejected.append(("pinjaman.csv", str(i), f"format salah: {e}"))
            continue
        if angsuran <= 0 or tunggakan < 0 or pokok < 0:
            rejected.append(("pinjaman.csv", str(i), "nominal tidak valid"))
            continue
        try:
            if store.upsert_pinjaman(r["no_rekening"].strip(), r["cif"].strip(), angsuran, jt, tunggakan, pokok):
                ok_p += 1
            else:
                rejected.append(("pinjaman.csv", str(i), f"CIF tidak dikenal: {r['cif']}"))
        except DatabaseError as e:
            db_reject("pinjaman.csv", i, e)

    try:
        with open(folder / "rejected.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "baris", "alasan"])
            w.writerows(rejected)
    except OSError as e:  # data sudah masuk; laporan gagal ditulis jangan membatalkan import
        log.error("gagal menulis rejected.csv: %s", e)

    summary = {"nasabah_ok": ok_n, "pinjaman_ok": ok_p, "ditolak": len(rejected)}
    log.info("import core banking selesai", extra={"ctx": summary})
    store.audit("system", "import_core_banking", summary)
    return {**summary, "rejected": rejected}


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=str(ROOT / "data" / "import"))
    args = p.parse_args()
    url = os.getenv("DATABASE_URL") or os.getenv("DB_PATH", str(ROOT / "data" / "collection.db"))
    try:
        result = run(Store(url), Path(args.dir))
    except AppError as e:
        log.error("import dibatalkan: %s", e.message)
        sys.exit(f"GAGAL: {e.message}")
    print(f"Database : {'PostgreSQL' if url.startswith('postgres') else 'SQLite'}")
    print(f"Nasabah  : {result['nasabah_ok']} OK")
    print(f"Pinjaman : {result['pinjaman_ok']} OK")
    print(f"Ditolak  : {result['ditolak']} baris (detail di data/import/rejected.csv)")
    for file, line, reason in result["rejected"]:
        print(f"  - {file} baris {line}: {reason}")
