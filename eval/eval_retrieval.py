"""Evaluasi RETRIEVAL (tanpa LLM, tanpa biaya): apakah bagian dokumen yang benar ditemukan?

    python -m eval.eval_retrieval

Metrik:
  hit@1 : bagian yang benar ada di posisi pertama
  hit@3 : bagian yang benar ada di 3 teratas (yang dikirim ke LLM)
  MRR   : rata-rata 1/peringkat bagian yang benar (1.0 = selalu di posisi pertama)
Kalau EMBEDDING_PROVIDER aktif, keyword-only dan hybrid dibandingkan berdampingan.
Kalau DATABASE_URL (PostgreSQL) diisi dan doc_chunks terisi, PgRetriever (full-text + pgvector) ikut diukur.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from app import jsonio  # noqa: E402
from app.rag import DOCS_DIR, HybridRetriever, PgRetriever, build_embedder, load_chunks  # noqa: E402


def evaluate(retriever, cases, k=3, verbose=False) -> dict:
    hit1 = hit3 = rr = 0.0
    for c in cases:
        sections = [h.chunk.section for h in retriever.search(c["q"], k=k)]
        rank = sections.index(c["expect"]) + 1 if c["expect"] in sections else None
        hit1 += rank == 1
        hit3 += rank is not None
        rr += 1 / rank if rank else 0
        if verbose:
            print(f"  [{'OK ' if rank else 'MISS'}] {c['q']}  ->  {sections[:k]}")
    n = len(cases)
    return {"hit@1": round(hit1 / n, 2), "hit@3": round(hit3 / n, 2), "mrr": round(rr / n, 2), "n": n}


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    cases = jsonio.load_file(ROOT / "eval" / "retrieval_cases.json", expect=list)
    chunks = load_chunks(DOCS_DIR)
    print(f"{len(chunks)} chunk dari {DOCS_DIR}\n\nKeyword (BM25):")
    print("  ", evaluate(HybridRetriever(chunks), cases, verbose=True))
    embedder = build_embedder()
    if embedder:
        print(f"\nHybrid (BM25 + {embedder.model}):")
        print("  ", evaluate(HybridRetriever(chunks, embedder), cases, verbose=True))

    url = os.getenv("DATABASE_URL", "")
    if url.startswith(("postgresql://", "postgres://")):
        from app.store import Store
        store = Store(url)
        if store.query("SELECT 1 FROM doc_chunks LIMIT 1"):
            print("\nPostgreSQL keyword (full-text):")
            print("  ", evaluate(PgRetriever(store), cases))
            if embedder:
                r = PgRetriever(store, embedder)
                print(f"\nPostgreSQL hybrid (full-text + {r.vector_backend}, {embedder.model}):")
                print("  ", evaluate(r, cases))
