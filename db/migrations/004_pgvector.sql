-- 004: vector search di PostgreSQL dengan pgvector.
--
-- embedding_vec : vector(384), dimensi model default fastembed
--                 (sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
--                 Pencarian: ORDER BY embedding_vec <=> query LIMIT n, dibantu index HNSW (cosine).
--                 Model dengan dimensi lain butuh migration BARU (kolom + index baru); jangan ubah file ini.
-- embedding     : kolom REAL[] lama dari 003 TETAP ADA untuk kompatibilitas:
--                 - fallback aplikasi bila extension vector tidak tersedia (cosine dihitung di Python),
--                 - sumber salinan data lama di bawah ini.
--                 Aplikasi tetap mengisi keduanya saat ingestion.
--
-- Butuh image pgvector/pgvector:pg16 (atau PostgreSQL dengan extension vector terpasang).
-- Kalau extension tidak tersedia, migration ini hanya memberi NOTICE dan tidak mengubah apa pun,
-- supaya app dan test tetap bisa jalan di postgres:16 biasa (vector search lewat fallback REAL[]).
-- Setelah pindah ke image pgvector, jalankan ulang migration ini (aman, semua langkah idempoten):
--   DELETE FROM schema_migrations WHERE version = '004_pgvector';   lalu   python -m scripts.migrate
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'vector') THEN
        RAISE NOTICE '004_pgvector: extension "vector" tidak tersedia, dilewati (pakai image pgvector/pgvector:pg16)';
        RETURN;
    END IF;

    CREATE EXTENSION IF NOT EXISTS vector;

    -- EXECUTE: tipe vector baru dikenal setelah CREATE EXTENSION di atas.
    EXECUTE 'ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS embedding_vec vector(384)';

    -- Salin embedding lama (REAL[]) yang dimensinya cocok.
    EXECUTE 'UPDATE doc_chunks SET embedding_vec = embedding::vector(384)
             WHERE embedding_vec IS NULL AND embedding IS NOT NULL
               AND array_length(embedding, 1) = 384';

    EXECUTE 'CREATE INDEX IF NOT EXISTS idx_doc_chunks_embedding_hnsw
             ON doc_chunks USING hnsw (embedding_vec vector_cosine_ops)';
END
$$;
