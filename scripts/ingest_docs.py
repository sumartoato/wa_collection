"""Masukkan dokumen data/docs/*.md ke PostgreSQL (tabel doc_chunks) untuk RAG.

    python -m scripts.ingest_docs

Idempoten: chunk yang tidak berubah dilewati (tidak di-embed ulang), chunk dari dokumen
yang dihapus ikut dihapus. Jalankan setiap kali dokumen kebijakan diperbarui.
"""
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.errors import AppError  # noqa: E402
from app.logging_setup import setup_logging  # noqa: E402
from app.rag import DOCS_DIR, build_embedder, ingest  # noqa: E402
from app.store import Store  # noqa: E402

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    setup_logging()
    url = os.getenv("DATABASE_URL", "")
    if not url.startswith(("postgresql://", "postgres://")):
        sys.exit("DATABASE_URL (PostgreSQL) belum diisi di .env")
    try:
        embedder = build_embedder()
        r = ingest(Store(url), DOCS_DIR, embedder)
    except (AppError, ValueError) as e:  # ValueError: dimensi embedding tidak cocok (check_dim)
        logging.getLogger("ingest").error("ingest dokumen gagal: %s", e)
        sys.exit(f"GAGAL: {e}")
    except ImportError as e:
        sys.exit(f"GAGAL: library embedding belum terpasang ({e.name}). Mis.: pip install fastembed")
    print(f"Dokumen  : {DOCS_DIR}")
    print(f"Chunk    : {r['total']} total | {r['upserted']} baru/berubah | {r['unchanged']} tidak berubah | "
          f"{r['deleted']} dihapus")
    print(f"Embedding: {r['embedded']} dibuat ({r['embedding_model'] or 'tidak aktif, keyword search saja'})")
