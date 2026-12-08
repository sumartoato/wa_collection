-- 002: dedup webhook WhatsApp.
-- Meta mengirim webhook "at-least-once": pesan yang sama bisa datang lebih dari sekali (retry).
-- message_id (wamid...) dijadikan PRIMARY KEY, jadi pesan yang sama hanya bisa diklaim sekali.
CREATE TABLE IF NOT EXISTS processed_messages (
    message_id   TEXT PRIMARY KEY,
    wa_id        TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'received' CHECK (status IN ('received', 'done', 'failed')),
    received_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_processed_messages_received ON processed_messages (received_at);
