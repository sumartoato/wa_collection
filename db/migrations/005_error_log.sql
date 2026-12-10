-- 005: salinan log ERROR/CRITICAL di database (app/error_sink.py), agar error bisa dicari dengan SQL
-- atau ditampilkan di dashboard. File logs/error.log tetap sumber utama: bila database mati, error
-- hanya ada di file (error "database mati" memang tidak bisa disimpan ke database yang mati).
-- Baris lebih tua dari ERROR_LOG_RETENTION_DAYS (default 90) dihapus saat aplikasi start.
CREATE TABLE IF NOT EXISTS error_log (
    id           BIGSERIAL PRIMARY KEY,
    waktu        TIMESTAMPTZ NOT NULL DEFAULT now(),
    level        TEXT NOT NULL,                     -- ERROR / CRITICAL
    logger       TEXT NOT NULL,                     -- modul asal: store, assistant, waha, app, ...
    request_id   TEXT,                              -- sama dengan header X-Request-ID & file log
    event        TEXT,                              -- event activity (mis. message_failed), bila ada
    message      TEXT NOT NULL,
    error_type   TEXT,                              -- nama exception, mis. OperationalError, TimeoutError
    stack_trace  TEXT,
    context      JSONB NOT NULL DEFAULT '{}'::jsonb, -- konteks terstruktur (sql, ms, status, wa tersamar, ...)
    host         TEXT                               -- hostname container/server
);
CREATE INDEX IF NOT EXISTS idx_error_log_waktu ON error_log (waktu DESC);
CREATE INDEX IF NOT EXISTS idx_error_log_request_id ON error_log (request_id);
CREATE INDEX IF NOT EXISTS idx_error_log_type_waktu ON error_log (error_type, waktu DESC);
