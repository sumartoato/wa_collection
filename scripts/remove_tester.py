"""Lepas nomor WhatsApp penguji dari nasabah dummy, sehingga nomor itu kembali jadi tamu (tidak terdaftar).

Kebalikan dari scripts.add_tester. wa_id nasabah yang tadinya memakai nomor penguji diganti nomor dummy
unik (6200000 + id 6 digit), jadi nasabahnya tetap ada tetapi tidak lagi bisa dihubungi dari nomor penguji.
Setelah dilepas, nomor penguji dilayani sebagai tamu: hanya FAQ/kebijakan lewat RAG bila GUEST_MODE=on,
atau ditolak bila GUEST_MODE=off.

    python -m scripts.remove_tester 6281234567890
    python -m scripts.remove_tester 081234567890              # format 08xx juga boleh
    docker compose exec app python -m scripts.remove_tester 6281234567890   # di VPS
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


def run(store: Store, wa: str) -> dict:
    wa_id = normalize_wa(wa)
    if not wa_id:
        raise ValueError(f"nomor WhatsApp tidak valid: {wa}")
    rows = store.query("SELECT id, cif, nama FROM nasabah WHERE wa_id = ?", (wa_id,))
    if not rows:
        raise ValueError(f"nomor {wa_id} tidak terdaftar ke nasabah mana pun (sudah jadi tamu)")
    row = rows[0]
    dummy = f"6200000{row['id']:06d}"
    store.execute("UPDATE nasabah SET wa_id = ? WHERE id = ?", (dummy, row["id"]))
    store.audit("admin", "tester_removed", {"cif": row["cif"], "wa": wa_id[-4:]})
    return {"cif": row["cif"], "nama": row["nama"], "wa_id": wa_id}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wa", help="nomor WhatsApp penguji (628xx atau 08xx)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    setup_logging()
    try:
        store = Store(os.getenv("DATABASE_URL") or os.getenv("DB_PATH", str(ROOT / "data" / "collection.db")))
        r = run(store, args.wa)
    except ValueError as e:
        sys.exit(str(e))
    except AppError as e:
        sys.exit(f"GAGAL: {e.message}")
    mode = "tamu (RAG saja)" if os.getenv("GUEST_MODE", "off").strip().lower() in ("1", "on", "true", "yes") \
        else "tidak terdaftar (GUEST_MODE=off, pesan ditolak)"
    print(f"OK: {r['wa_id']} dilepas dari {r['nama']} ({r['cif']}); sekarang dilayani sebagai {mode}")


if __name__ == "__main__":
    main()
