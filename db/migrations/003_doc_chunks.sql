-- 003: penyimpanan dokumen untuk RAG.
-- search_text  : teks yang sudah dinormalisasi aplikasi (lowercase, stopword, stemming sederhana)
-- tsv          : full-text index PostgreSQL dari search_text (keyword search, index GIN)
-- embedding    : vektor embedding (REAL[]), diisi jika EMBEDDING_PROVIDER aktif
--                Untuk korpus besar: ganti ke pgvector (kolom vector + index HNSW).
-- content_hash : dipakai ingestion agar hanya chunk yang berubah yang di-embed ulang (idempoten).
CREATE TABLE IF NOT EXISTS doc_chunks (
    id               TEXT PRIMARY KEY,
    source           TEXT NOT NULL,
    title            TEXT NOT NULL,
    section          TEXT NOT NULL,
    content          TEXT NOT NULL,
    content_hash     TEXT NOT NULL,
    search_text      TEXT NOT NULL,
    tsv              TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', search_text)) STORED,
    embedding        REAL[],
    embedding_model  TEXT,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_doc_chunks_tsv ON doc_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_doc_chunks_source ON doc_chunks (source);
