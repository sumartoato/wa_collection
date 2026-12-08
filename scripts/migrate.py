"""Jalankan / cek migration PostgreSQL.

    python -m scripts.migrate            # terapkan migration yang belum dijalankan
    python -m scripts.migrate --status   # lihat status setiap migration
"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.migrate import migrate, status  # noqa: E402

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--status", action="store_true")
    args = p.parse_args()

    url = os.getenv("DATABASE_URL", "")
    if not url.startswith(("postgresql://", "postgres://")):
        sys.exit("DATABASE_URL (PostgreSQL) belum diisi di .env")

    if args.status:
        for version, state in status(url):
            print(f"  [{state:7}] {version}")
    else:
        baru = migrate(url)
        print(f"Selesai. {len(baru)} migration baru diterapkan." if baru else "Database sudah versi terbaru.")
