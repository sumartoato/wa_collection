"""Salin log ERROR/CRITICAL ke tabel error_log (db/migrations/005_error_log.sql).

Desain
- Non-blocking: handler hanya memasukkan record ke antrean (maks ERROR_LOG_QUEUE_SIZE). Thread terpisah
  (QueueListener) yang menulis ke database, jadi request nasabah tidak menunggu INSERT error_log,
  termasuk saat database lambat/mati (koneksi bisa menunggu sampai DB_CONNECT_TIMEOUT detik).
- Tidak rekursif: INSERT memakai Store.insert_error_log() yang TIDAK menulis log. Bila gagal, hanya
  ditulis ke stderr (maks sekali per menit), lalu record dibuang. Error aslinya tetap ada di logs/error.log.
- Antrean penuh -> record dibuang dan dihitung (tidak pernah memblokir aplikasi).

Aktif bila ERROR_LOG_DB=on (default). Dipasang di lifespan app (app/main.py).
"""
import copy
import logging
import logging.handlers
import os
import queue
import socket
import sys
import time

from app.logging_setup import request_id_var

HOST = socket.gethostname()
_formatter = logging.Formatter()
_state: dict = {}


def enabled() -> bool:
    return os.getenv("ERROR_LOG_DB", "on").strip().lower() in ("1", "on", "true", "yes")


class _EnqueueHandler(logging.handlers.QueueHandler):
    """Dipanggil di thread aplikasi: tangkap request_id & stack trace sekarang, lalu masuk antrean."""

    def __init__(self, q: queue.Queue):
        super().__init__(q)
        self.dropped = 0

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        rec = copy.copy(record)
        rec.sink_message = record.getMessage()
        rec.sink_request_id = request_id_var.get()  # contextvar hanya terbaca di thread asal
        rec.sink_error_type = record.exc_info[0].__name__ if record.exc_info and record.exc_info[0] else None
        rec.sink_stack = _formatter.formatException(record.exc_info) if record.exc_info else None
        rec.exc_info, rec.exc_text, rec.args = None, None, None
        return rec

    def enqueue(self, record: logging.LogRecord) -> None:
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1


class _DbWriter(logging.Handler):
    """Dipanggil di thread listener: tulis satu baris error_log."""

    def __init__(self, store):
        super().__init__(logging.ERROR)
        self.store = store
        self.failed = 0
        self._last_warn: float | None = None  # bukan 0.0: monotonic() bisa < 60 di mesin yang baru boot

    def emit(self, record: logging.LogRecord) -> None:
        ctx = getattr(record, "ctx", None)
        ctx = ctx if isinstance(ctx, dict) else {}
        row = {
            "level": record.levelname,
            "logger": record.name,
            "request_id": None if record.sink_request_id == "-" else record.sink_request_id,
            "event": getattr(record, "event", None),
            "message": record.sink_message[:4000],
            "error_type": record.sink_error_type or (str(ctx["error"]) if ctx.get("error") else None),
            "stack_trace": (record.sink_stack or "")[-20000:] or None,
            "context": ctx,
            "host": HOST,
        }
        try:
            self.store.insert_error_log(row)
        except Exception as e:  # JANGAN memakai logging di sini (rekursif)
            self.failed += 1
            now = time.monotonic()
            if self._last_warn is None or now - self._last_warn > 60:
                self._last_warn = now
                sys.stderr.write(f"[error_sink] gagal menyimpan error_log ke database ({type(e).__name__}); "
                                 f"error tetap tercatat di logs/error.log. Total gagal: {self.failed}\n")


def install(store, level: int = logging.ERROR) -> None:
    """Pasang (atau pasang ulang ke store lain) handler error_log di root logger."""
    uninstall()
    q: queue.Queue = queue.Queue(maxsize=int(os.getenv("ERROR_LOG_QUEUE_SIZE", "1000")))
    handler = _EnqueueHandler(q)
    handler.setLevel(level)
    writer = _DbWriter(store)
    listener = logging.handlers.QueueListener(q, writer)
    logging.getLogger().addHandler(handler)
    listener.start()
    _state.update(queue=q, handler=handler, writer=writer, listener=listener)


def uninstall() -> None:
    """Lepas handler dan tulis sisa antrean (dipanggil saat aplikasi berhenti)."""
    if not _state:
        return
    logging.getLogger().removeHandler(_state["handler"])
    _state["listener"].stop()  # memproses sisa antrean lalu berhenti
    _state.clear()


def flush(timeout: float = 5.0) -> bool:
    """Tunggu sampai antrean kosong (untuk test, simulasi, atau sebelum shutdown). True bila selesai."""
    q = _state.get("queue")
    if q is None:
        return True
    deadline = time.monotonic() + timeout
    while q.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.01)
    return not q.unfinished_tasks


def stats() -> dict:
    if not _state:
        return {"installed": False}
    return {"installed": True, "queued": _state["queue"].qsize(), "dropped": _state["handler"].dropped,
            "failed": _state["writer"].failed}
