"""RAG: dokumen kebijakan BPR -> chunk -> pencarian hybrid (keyword + vector) -> sumber/citation.

Alur
    data/docs/*.md --load_chunks()--> Chunk (id, judul, bagian, teks, hash)
        |                                   |
        |  scripts/ingest_docs.py (PostgreSQL, idempoten: hanya chunk yang berubah, atau yang
        |  embedding_vec-nya masih kosong, yang di-embed ulang)
        v                                   v
    HybridRetriever (in-memory, SQLite/test)   PgRetriever (tabel doc_chunks)
        keyword : BM25                          keyword : full-text search (tsvector + GIN)
        vector  : cosine di Python              vector  : pgvector, embedding_vec vector(384) + index HNSW
                                                          ORDER BY embedding_vec <=> query LIMIT 20
                                                          (fallback: REAL[] + cosine di Python bila
                                                          extension/kolom vector belum ada)
        gabung  : Reciprocal Rank Fusion (RRF)
        guard   : kalau tidak ada yang relevan -> [] (asisten tidak menjawab dari pengetahuan umum)

Embedding opsional (tanpa embedding: keyword search saja):
    EMBEDDING_PROVIDER=none      -> keyword saja (default, tanpa download/API)
    EMBEDDING_PROVIDER=fastembed -> model lokal multibahasa 384 dimensi (gratis, ~220 MB sekali download)
    EMBEDDING_PROVIDER=openai    -> endpoint /embeddings yang kompatibel OpenAI
Kolom pgvector berdimensi tetap (VECTOR_DIM = 384, migration 004). Model dengan dimensi lain
butuh migration baru; aplikasi berhenti dengan error yang jelas daripada menyimpan vektor yang salah.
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

from app.errors import ExternalServiceError

log = logging.getLogger("rag")
DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"
VECTOR_DIM = 384  # dimensi kolom doc_chunks.embedding_vec (db/migrations/004_pgvector.sql)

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
        try:
            return [d.embedding for d in self._c.embeddings.create(model=self.model, input=texts).data]
        except Exception as e:  # openai.APIError, timeout, koneksi
            log.error("embedding API gagal (%s, %d teks): %s", self.model, len(texts), type(e).__name__,
                      exc_info=True)
            raise ExternalServiceError("embedding", type(e).__name__) from e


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
        self._vec_ids = self._ids  # id yang punya vektor, urutannya sama dengan self.vectors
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
        sims = sorted(((cosine(q, v), cid) for v, cid in zip(self.vectors, self._vec_ids)), reverse=True)
        return [cid for s, cid in sims if s >= self.min_vector_sim][:20]

    def search(self, query: str, k: int = 3) -> list[Hit]:
        kw, vec = self.keyword_ranking(query), self.vector_ranking(query)
        hits = []
        for cid, score in rrf([kw, vec])[:k]:
            signals = {name: r.index(cid) + 1 for name, r in (("keyword", kw), ("vector", vec)) if cid in r}
            hits.append(Hit(self.chunks[cid], round(score, 4), signals))
        return hits


# --------------------------------------------------------------------------- pgvector
def has_pgvector(store) -> bool:
    """True jika kolom doc_chunks.embedding_vec bertipe vector ada (migration 004 + extension vector)."""
    if not store.is_pg:
        return False
    return bool(store.query(
        """SELECT 1 FROM information_schema.columns
           WHERE table_schema = current_schema() AND table_name = 'doc_chunks'
             AND column_name = 'embedding_vec' AND udt_name = 'vector'"""))


def _warn_no_pgvector(store) -> None:
    hint = "pakai image pgvector/pgvector:pg16"
    if store.query("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"):
        # extension sudah bisa dipasang, tetapi 004 tercatat sudah jalan saat extension belum ada
        hint = ("extension sudah tersedia; jalankan ulang migration: DELETE FROM schema_migrations "
                "WHERE version = '004_pgvector'; lalu python -m scripts.migrate")
    log.warning("pgvector tidak aktif (kolom doc_chunks.embedding_vec tidak ada): vector search memakai "
                "fallback REAL[] + cosine di Python. %s", hint)


def check_dim(vec: list[float], model) -> None:
    if len(vec) != VECTOR_DIM:
        raise ValueError(
            f"Model embedding {model!r} menghasilkan vektor {len(vec)} dimensi, sedangkan kolom pgvector "
            f"doc_chunks.embedding_vec berdimensi {VECTOR_DIM}. Pakai model {VECTOR_DIM} dimensi "
            "(default fastembed: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), atau buat "
            f"migration baru (mis. db/migrations/005_...sql) dengan kolom vector({len(vec)}) + index HNSW-nya "
            "dan sesuaikan VECTOR_DIM di app/rag.py.")


def to_pgvector(vec: list[float]) -> str:
    """Literal teks pgvector '[0.1,0.2,...]', dikirim sebagai parameter lalu di-cast ?::vector."""
    from pgvector import Vector  # pip install pgvector

    return Vector(vec).to_text()


# --------------------------------------------------------------------------- retriever (PostgreSQL)
class PgRetriever(HybridRetriever):
    """Membaca chunk dari tabel doc_chunks (diisi scripts/ingest_docs.py).

    Keyword: full-text search PostgreSQL (tsvector + index GIN).
    Vector : pgvector, nearest neighbour langsung di SQL (index HNSW, jarak cosine); vektor tidak
             dimuat ke aplikasi. Fallback bila extension/kolom vector belum ada: REAL[] + cosine di Python.
    """

    mode = "postgres"

    def __init__(self, store, embedder=None, min_vector_sim: float = 0.45):
        self.store, self.embedder, self.min_vector_sim = store, embedder, min_vector_sim
        self.pgvector = has_pgvector(store)
        self.vector_backend = None
        self.vectors, self._vec_ids = None, []
        model = getattr(embedder, "model", None)
        vec_col = "embedding_vec IS NOT NULL" if self.pgvector else "embedding IS NOT NULL"
        rows = store.query(f"SELECT id, source, title, section, content, embedding_model, {vec_col} AS has_vec "
                           "FROM doc_chunks")
        self.chunks = {r["id"]: Chunk(r["id"], r["source"], r["title"], r["section"], r["content"]) for r in rows}
        self._ids = list(self.chunks)
        if not embedder:
            return

        if self.pgvector:
            check_dim(embedder.embed(["cek dimensi"])[0], model)  # gagal di awal, bukan saat nasabah bertanya
            self.vector_backend = "pgvector"
        else:
            _warn_no_pgvector(store)
            vec_rows = store.query("SELECT id, embedding FROM doc_chunks WHERE embedding IS NOT NULL "
                                   "AND embedding_model = ?", (model,))
            self._vec_ids = [r["id"] for r in vec_rows]
            self.vectors = [r["embedding"] for r in vec_rows]
            self.vector_backend = "real[] (python)"

        usable = sum(1 for r in rows if r["has_vec"] and r["embedding_model"] == model)
        if usable < len(rows):
            log.warning("%d chunk belum punya embedding model %s. Jalankan: python -m scripts.ingest_docs",
                        len(rows) - usable, model)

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
        if not self.embedder:
            return []
        if not self.pgvector:  # fallback: semua vektor sudah dimuat, cosine di Python
            return super().vector_ranking(query) if self.vectors else []
        q = self.embedder.embed([query])[0]
        check_dim(q, self.embedder.model)
        qv = to_pgvector(q)
        rows = self.store.query(
            """SELECT id, 1 - (embedding_vec <=> ?::vector) AS sim FROM doc_chunks
               WHERE embedding_vec IS NOT NULL AND embedding_model = ?
               ORDER BY embedding_vec <=> ?::vector LIMIT 20""",
            (qv, self.embedder.model, qv))
        # sim NaN (vektor nol) gagal di perbandingan ini, jadi ikut tersaring
        return [r["id"] for r in rows if r["sim"] is not None and r["sim"] >= self.min_vector_sim]


# --------------------------------------------------------------------------- ingestion (PostgreSQL)
def ingest(store, folder: Path = DOCS_DIR, embedder=None) -> dict:
    """Sinkronkan data/docs ke tabel doc_chunks. Idempoten:
    - chunk baru/berubah (hash beda, atau model embedding beda) -> upsert (+ embed ulang),
    - chunk tidak berubah -> dilewati (tidak memanggil API embedding lagi), KECUALI pgvector aktif
      dan embedding_vec-nya masih kosong (mis. tepat setelah migration 004) -> di-embed,
    - chunk yang dokumennya dihapus/diubah -> dihapus dari tabel.
    Vektor disimpan di embedding_vec (pgvector) dan juga di embedding REAL[] (fallback/kompatibilitas)."""
    chunks = load_chunks(folder)
    model = getattr(embedder, "model", None)
    pgvec = has_pgvector(store)
    if embedder and not pgvec:
        _warn_no_pgvector(store)
    has_vec = "embedding_vec IS NOT NULL" if pgvec else "TRUE"
    existing = {r["id"]: r for r in store.query(
        f"SELECT id, content_hash, embedding_model, {has_vec} AS has_vec FROM doc_chunks")}

    def needs_upsert(c: Chunk) -> bool:
        old = existing.get(c.id)
        if old is None or old["content_hash"] != c.content_hash:
            return True
        return bool(embedder) and (old["embedding_model"] != model or not old["has_vec"])

    changed = [c for c in chunks if needs_upsert(c)]
    vectors = embedder.embed([f"{c.section}: {c.text}" for c in changed]) if embedder and changed else []
    if vectors and pgvec:
        check_dim(vectors[0], model)  # sebelum menulis apa pun

    vec_col, vec_val, vec_set = ("", "", "")
    if pgvec:
        vec_col, vec_val, vec_set = (", embedding_vec", ", ?::vector", " embedding_vec = excluded.embedding_vec,")
    for i, c in enumerate(changed):
        vec = vectors[i] if vectors else None
        args = [c.id, c.source, c.title, c.section, c.text, c.content_hash, c.search_text, vec,
                model if vec else None]
        if pgvec:
            args.append(to_pgvector(vec) if vec else None)
        store.execute(
            f"""INSERT INTO doc_chunks (id, source, title, section, content, content_hash, search_text,
                                       embedding, embedding_model{vec_col}, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?{vec_val}, now())
               ON CONFLICT (id) DO UPDATE SET source = excluded.source, title = excluded.title,
                 section = excluded.section, content = excluded.content, content_hash = excluded.content_hash,
                 search_text = excluded.search_text, embedding = excluded.embedding,{vec_set}
                 embedding_model = excluded.embedding_model, updated_at = now()""",
            tuple(args))

    current = {c.id for c in chunks}
    stale = [cid for cid in existing if cid not in current]
    for cid in stale:
        store.execute("DELETE FROM doc_chunks WHERE id = ?", (cid,))

    summary = {"total": len(chunks), "upserted": len(changed), "unchanged": len(chunks) - len(changed),
               "deleted": len(stale), "embedded": len(vectors), "embedding_model": model,
               "vector_store": ("pgvector" if pgvec else "real[]") if vectors else None}
    log.info("ingest dokumen selesai", extra={"ctx": summary})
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
    info = {"mode": retriever.mode, "chunks": len(retriever.chunks), "search": kinds}
    if getattr(retriever, "vector_backend", None):
        info["vector"] = retriever.vector_backend
    return json.dumps(info)
