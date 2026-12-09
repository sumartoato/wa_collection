"""RAG: dokumen kebijakan BPR -> chunk -> pencarian hybrid (keyword + vector) -> sumber/citation.

Alur
    data/docs/*.md --load_chunks()--> Chunk (id, judul, bagian, teks, hash)
        |                                   |
        |  scripts/ingest_docs.py (PostgreSQL, idempoten: hanya chunk yang berubah di-embed ulang)
        v                                   v
    HybridRetriever (in-memory, SQLite/test)   PgRetriever (tabel doc_chunks)
        keyword : BM25                          keyword : full-text search (tsvector + GIN)
        vector  : cosine similarity (opsional, jika EMBEDDING_PROVIDER diisi)
        gabung  : Reciprocal Rank Fusion (RRF)
        guard   : kalau tidak ada yang relevan -> [] (asisten tidak menjawab dari pengetahuan umum)

Embedding opsional:
    EMBEDDING_PROVIDER=none      -> keyword saja (default, tanpa download/API)
    EMBEDDING_PROVIDER=fastembed -> model lokal multibahasa (gratis, ~220 MB sekali download)
    EMBEDDING_PROVIDER=openai    -> endpoint /embeddings yang kompatibel OpenAI
"""
import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from rank_bm25 import BM25Okapi

log = logging.getLogger("rag")
DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"

STOP = set("yang dan di ke dari untuk dengan atau pada ini itu apa berapa bagaimana kapan saya bisa boleh ya "
           "kalau mau sudah belum ada apakah kah dong sih nya".split())
# Sinonim/istilah sehari-hari -> istilah di dokumen (BM25 hanya mencocokkan kata; vector search tidak butuh ini)
SYN = {"telat": "keterlambatan denda", "terlambat": "keterlambatan denda", "nunggak": "tunggak terlambat",
       "cicilan": "angsuran", "lunas": "pelunasan", "keringanan": "restrukturisasi",
       "otp": "otp pin password", "va": "virtual account", "rekening": "virtual account",
       "buka": "operasional", "tutup": "operasional", "bpkb": "jaminan", "sertifikat": "jaminan",
       "debt": "penagihan", "collector": "petugas penagihan", "kasar": "larangan pengaduan",
       "ancam": "mengancam larangan", "nomor": "data", "hp": "data", "ganti": "perubahan"}


def _stem(w: str) -> str:
    """Stemmer Indonesia yang sangat sederhana (cukup untuk demo)."""
    for suf in ("nya", "kan", "an"):
        if len(w) > 5 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    for pre in ("mem", "men", "me", "pe", "ber", "di", "ter", "ke"):
        if len(w) > 5 and w.startswith(pre):
            w = w[len(pre):]
            break
    return w


def tokens(text: str, expand: bool = False) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]
    if expand:
        words += [s for w in words for s in SYN.get(w, "").split()]
    return [_stem(w) for w in words]


# --------------------------------------------------------------------------- chunk
@dataclass(frozen=True)
class Chunk:
    id: str
    source: str     # nama file tanpa .md
    title: str      # judul dokumen
    section: str    # judul bagian (## ...)
    text: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.title}\n{self.section}\n{self.text}".encode()).hexdigest()

    @property
    def citation(self) -> str:
        return f"{self.title.split(' — ')[0]} › {self.section}"

    @property
    def search_text(self) -> str:
        """Teks yang di-index untuk keyword search (judul bagian ikut, agar 'deposit' cocok ke bagian 'Deposit')."""
        return " ".join(tokens(f"{self.section} {self.text}"))


def load_chunks(folder: Path = DOCS_DIR, max_chars: int = 600) -> list[Chunk]:
    """Chunk per bagian (## ...). Bagian panjang dipecah per paragraf, maks ~max_chars per chunk."""
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        title, section, buf, n = path.stem, "Umum", [], 0

        def flush():
            nonlocal buf, n
            if buf:
                n += 1
                slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
                chunks.append(Chunk(f"{path.stem}#{slug}-{n}", path.stem, title, section, " ".join(buf)))
                buf = []

        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                flush()
                section, n = line[3:].strip(), 0
            elif line:
                if buf and len(" ".join(buf)) + len(line) > max_chars:
                    flush()
                buf.append(line)
        flush()
    return chunks


@dataclass
class Hit:
    chunk: Chunk
    score: float
    signals: dict = field(default_factory=dict)  # mis. {"keyword": 1, "vector": 3} = peringkat di tiap metode


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: gabungkan beberapa ranking jadi satu (tidak perlu menyamakan skala skor)."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score.items(), key=lambda x: -x[1])


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# --------------------------------------------------------------------------- embedding
class FastEmbedEmbedder:
    def __init__(self, model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        from fastembed import TextEmbedding  # pip install fastembed

        self.model = model
        self._m = TextEmbedding(model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._m.embed(texts)]


class OpenAIEmbedder:
    def __init__(self, model: str, api_key: str | None, base_url: str | None):
        from openai import OpenAI

        self.model = model
        self._c = OpenAI(api_key=api_key, base_url=base_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [d.embedding for d in self._c.embeddings.create(model=self.model, input=texts).data]


def build_embedder():
    provider = os.getenv("EMBEDDING_PROVIDER", "none").lower()
    if provider == "fastembed":
        return FastEmbedEmbedder(os.getenv("EMBEDDING_MODEL") or
                                 "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    if provider == "openai":
        return OpenAIEmbedder(os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
                              os.getenv("EMBEDDING_API_KEY"), os.getenv("EMBEDDING_BASE_URL"))
    return None


# --------------------------------------------------------------------------- retriever (in-memory)
class HybridRetriever:
    """Dipakai untuk SQLite/test, atau saat tabel doc_chunks di PostgreSQL masih kosong."""

    mode = "memory"

    def __init__(self, chunks: list[Chunk], embedder=None, min_vector_sim: float = 0.45):
        self.chunks = {c.id: c for c in chunks}
        self._ids = [c.id for c in chunks]
        self.bm25 = BM25Okapi([c.search_text.split() for c in chunks])
        self.embedder, self.min_vector_sim = embedder, min_vector_sim
        self.vectors = embedder.embed([f"{c.section}: {c.text}" for c in chunks]) if embedder else None

    @classmethod
    def from_folder(cls, folder: Path = DOCS_DIR, embedder=None):
        return cls(load_chunks(folder), embedder)

    def keyword_ranking(self, query: str) -> list[str]:
        scores = self.bm25.get_scores(tokens(query, expand=True))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self._ids[i] for i in order if scores[i] > 0][:20]

    def vector_ranking(self, query: str) -> list[str]:
        if not self.embedder:
            return []
        q = self.embedder.embed([query])[0]
        sims = sorted(((cosine(q, v), cid) for v, cid in zip(self.vectors, self._ids)), reverse=True)
        return [cid for s, cid in sims if s >= self.min_vector_sim][:20]

    def search(self, query: str, k: int = 3) -> list[Hit]:
        kw, vec = self.keyword_ranking(query), self.vector_ranking(query)
        hits = []
        for cid, score in rrf([kw, vec])[:k]:
            signals = {name: r.index(cid) + 1 for name, r in (("keyword", kw), ("vector", vec)) if cid in r}
            hits.append(Hit(self.chunks[cid], round(score, 4), signals))
        return hits


# --------------------------------------------------------------------------- retriever (PostgreSQL)
class PgRetriever(HybridRetriever):
    """Membaca chunk dari tabel doc_chunks (diisi scripts/ingest_docs.py).

    Keyword: full-text search PostgreSQL (tsvector + index GIN).
    Vector : embedding disimpan sebagai REAL[] dan dihitung di aplikasi; cukup untuk ratusan-ribuan chunk.
             Untuk skala besar: ganti ke pgvector (kolom vector + index HNSW).
    """

    mode = "postgres"

    def __init__(self, store, embedder=None, min_vector_sim: float = 0.45):
        self.store, self.embedder, self.min_vector_sim = store, embedder, min_vector_sim
        rows = store.query("SELECT id, source, title, section, content, embedding, embedding_model FROM doc_chunks")
        self.chunks = {r["id"]: Chunk(r["id"], r["source"], r["title"], r["section"], r["content"]) for r in rows}
        self._ids = list(self.chunks)
        model = getattr(embedder, "model", None)
        usable = [r for r in rows if embedder and r["embedding"] and r["embedding_model"] == model]
        self._vec_ids = [r["id"] for r in usable]
        self.vectors = [r["embedding"] for r in usable]
        if embedder and len(usable) < len(rows):
            log.warning("%d chunk belum punya embedding model %s. Jalankan: python -m scripts.ingest_docs",
                        len(rows) - len(usable), model)

    def keyword_ranking(self, query: str) -> list[str]:
        terms = sorted(set(tokens(query, expand=True)))
        if not terms:
            return []
        rows = self.store.query(
            """SELECT id FROM doc_chunks, to_tsquery('simple', ?) q
               WHERE tsv @@ q ORDER BY ts_rank(tsv, q, 1) DESC, id LIMIT 20""",
            (" | ".join(terms),))
        return [r["id"] for r in rows]

    def vector_ranking(self, query: str) -> list[str]:
        if not self.embedder or not self.vectors:
            return []
        q = self.embedder.embed([query])[0]
        sims = sorted(((cosine(q, v), cid) for v, cid in zip(self.vectors, self._vec_ids)), reverse=True)
        return [cid for s, cid in sims if s >= self.min_vector_sim][:20]


# --------------------------------------------------------------------------- ingestion (PostgreSQL)
def ingest(store, folder: Path = DOCS_DIR, embedder=None) -> dict:
    """Sinkronkan data/docs ke tabel doc_chunks. Idempoten:
    - chunk baru/berubah (hash beda) -> upsert (+ embed ulang),
    - chunk tidak berubah -> dilewati (tidak memanggil API embedding lagi),
    - chunk yang dokumennya dihapus/diubah -> dihapus dari tabel."""
    chunks = load_chunks(folder)
    model = getattr(embedder, "model", None)
    existing = {r["id"]: r for r in store.query("SELECT id, content_hash, embedding_model FROM doc_chunks")}

    changed = [c for c in chunks
               if c.id not in existing or existing[c.id]["content_hash"] != c.content_hash
               or (embedder and existing[c.id]["embedding_model"] != model)]
    vectors = embedder.embed([f"{c.section}: {c.text}" for c in changed]) if embedder and changed else []

    for i, c in enumerate(changed):
        store.execute(
            """INSERT INTO doc_chunks (id, source, title, section, content, content_hash, search_text,
                                       embedding, embedding_model, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, now())
               ON CONFLICT (id) DO UPDATE SET source = excluded.source, title = excluded.title,
                 section = excluded.section, content = excluded.content, content_hash = excluded.content_hash,
                 search_text = excluded.search_text, embedding = excluded.embedding,
                 embedding_model = excluded.embedding_model, updated_at = now()""",
            (c.id, c.source, c.title, c.section, c.text, c.content_hash, c.search_text,
             vectors[i] if vectors else None, model if vectors else None))

    current = {c.id for c in chunks}
    stale = [cid for cid in existing if cid not in current]
    for cid in stale:
        store.execute("DELETE FROM doc_chunks WHERE id = ?", (cid,))

    summary = {"total": len(chunks), "upserted": len(changed), "unchanged": len(chunks) - len(changed),
               "deleted": len(stale), "embedded": len(vectors), "embedding_model": model}
    store.audit("system", "ingest_docs", summary)
    return summary


def build_retriever(store, embedder=None):
    """PostgreSQL + doc_chunks terisi -> PgRetriever; selain itu baca langsung dari data/docs."""
    if store.is_pg and store.query("SELECT 1 FROM doc_chunks LIMIT 1"):
        return PgRetriever(store, embedder)
    if store.is_pg:
        log.warning("Tabel doc_chunks kosong; RAG membaca file langsung. Jalankan: python -m scripts.ingest_docs")
    return HybridRetriever.from_folder(DOCS_DIR, embedder)


def describe(retriever) -> str:
    kinds = "keyword + vector" if retriever.embedder else "keyword (BM25/full-text)"
    return json.dumps({"mode": retriever.mode, "chunks": len(retriever.chunks), "search": kinds})
