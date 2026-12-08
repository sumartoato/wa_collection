-- 001: skema awal (nasabah, pinjaman, janji_bayar, audit_log).
-- Memakai IF NOT EXISTS agar aman untuk database yang dibuat sebelum ada sistem migration.


CREATE TABLE IF NOT EXISTS nasabah (
    id        SERIAL PRIMARY KEY,
    cif       TEXT NOT NULL UNIQUE,            -- nomor CIF dari core banking
    nama      TEXT NOT NULL,
    wa_id     TEXT NOT NULL UNIQUE             -- nomor WhatsApp terdaftar, format 628xxx
);

CREATE TABLE IF NOT EXISTS pinjaman (
    no_rekening   TEXT PRIMARY KEY,
    nasabah_id    INTEGER NOT NULL REFERENCES nasabah(id),
    angsuran      BIGINT NOT NULL CHECK (angsuran > 0),
    jatuh_tempo   DATE NOT NULL,
    tunggakan     BIGINT NOT NULL DEFAULT 0 CHECK (tunggakan >= 0),
    sisa_pokok    BIGINT NOT NULL CHECK (sisa_pokok >= 0)
);
CREATE INDEX IF NOT EXISTS idx_pinjaman_nasabah ON pinjaman (nasabah_id);
CREATE INDEX IF NOT EXISTS idx_pinjaman_jatuh_tempo ON pinjaman (jatuh_tempo);

CREATE TABLE IF NOT EXISTS janji_bayar (
    id            SERIAL PRIMARY KEY,
    no_rekening   TEXT NOT NULL REFERENCES pinjaman(no_rekening),
    tanggal_janji DATE NOT NULL,
    jumlah        BIGINT NOT NULL CHECK (jumlah > 0),
    dibuat        TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Audit trail untuk auditabilitas (OJK). detail berupa JSONB agar bisa di-query.
CREATE TABLE IF NOT EXISTS audit_log (
    id        BIGSERIAL PRIMARY KEY,
    waktu     TIMESTAMPTZ NOT NULL DEFAULT now(),
    aktor     TEXT NOT NULL,
    aksi      TEXT NOT NULL,
    detail    JSONB
);
CREATE INDEX IF NOT EXISTS idx_audit_aktor_waktu ON audit_log (aktor, waktu);
