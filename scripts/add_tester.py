"""Pakai nomor WhatsApp penguji sebagai salah satu nasabah dummy (untuk demo/UAT lewat WhatsApp).

Asisten mengenali nasabah dari nomor WA, jadi nomor HP penguji harus terdaftar dulu.
Nomor yang sebelumnya dipakai nasabah lain dilepas dulu (kolom wa_id unik).

    python -m scripts.add_tester 6281234567890                 # dipasang ke CIF0001
    python -m scripts.add_tester 081234567890 --cif CIF0002   # format 08xx juga boleh
    docker compose exec app python -m scripts.add_tester 6281234567890   # di VPS
"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.errors import AppError
from app.logging_setup import setup_logging
from app.store import Store
from scripts.import_core_banking import normalize_wa

ROOT = Path(__file__).resolve().parent.parent


def run(store: Store, wa: str, cif: str = "CIF0001") -> dict:
    wa_id = normalize_wa(wa)
    if not wa_id:
        raise ValueError(f"nomor WhatsApp tidak valid: {wa}")
    row = store.query("SELECT id, nama, wa_id FROM nasabah WHERE cif = ?", (cif,))
    if not row:
        raise ValueError(f"CIF {cif} tidak ada. Jalankan dulu: python -m scripts.import_core_banking")
    # Lepas nomor ini dari nasabah lain (diganti nomor dummy unik) supaya UNIQUE(wa_id) tidak bentrok.
    for other in store.query("SELECT id, cif FROM nasabah WHERE wa_id = ? AND cif <> ?", (wa_id, cif)):
        store.execute("UPDATE nasabah SET wa_id = ? WHERE id = ?", (f"6200000{other['id']:06d}", other["id"]))
    store.execute("UPDATE nasabah SET wa_id = ? WHERE cif = ?", (wa_id, cif))
    store.audit("admin", "tester_assigned", {"cif": cif, "wa": wa_id[-4:], "sebelumnya": row[0]["wa_id"][-4:]})
    return {"cif": cif, "nama": row[0]["nama"], "wa_id": wa_id}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wa", help="nomor WhatsApp penguji (628xx atau 08xx)")
    ap.add_argument("--cif", default="CIF0001", help="nasabah dummy yang dipakai (default CIF0001)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    setup_logging()
    try:
        store = Store(os.getenv("DATABASE_URL") or os.getenv("DB_PATH", str(ROOT / "data" / "collection.db")))
        r = run(store, args.wa, args.cif)
    except ValueError as e:
        sys.exit(str(e))
    except AppError as e:
        sys.exit(f"GAGAL: {e.message}")
    print(f"OK: {r['wa_id']} sekarang dikenali sebagai {r['nama']} ({r['cif']})")


if __name__ == "__main__":
    main()
