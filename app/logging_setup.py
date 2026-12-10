"""Logging terpusat untuk seluruh aplikasi (API, background task, dan script CLI).

Keluaran
    console            : teks ringkas, untuk `docker compose logs` / terminal developer
    logs/app.log       : SEMUA log (JSON per baris), dirotasi harian, disimpan LOG_RETENTION_DAYS hari
    logs/error.log     : hanya ERROR ke atas (JSON), untuk alerting / investigasi cepat
    logs/activity.log  : jejak aktivitas bisnis (pesan masuk, panggilan LLM, tool, kirim WA, audit, import, ...)

Setiap baris membawa request_id (header X-Request-ID, atau dibuat otomatis per request HTTP), sehingga
satu pesan nasabah bisa ditelusuri dari webhook -> LLM -> tool -> database -> balasan WhatsApp.

Data pribadi: JANGAN log isi pesan, nomor rekening utuh, atau nomor WA utuh. Pakai mask_id() untuk nomor.

Konfigurasi (.env)
    LOG_LEVEL=INFO            DEBUG menampilkan setiap query database beserta durasinya
    LOG_DIR=logs              kosongkan / "-" untuk menonaktifkan file log (console saja)
    LOG_RETENTION_DAYS=30
    LOG_CONSOLE_FORMAT=text   text | json
"""
import contextvars
import json
import logging
import logging.handlers
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_activity = logging.getLogger("activity")
_configured = False


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def mask_id(value) -> str:
    """'6281234567890' -> '***7890', '6281234567890@c.us' -> '***7890@c.us'. Untuk nomor WA / chat id di log."""
    user, at, domain = str(value or "").partition("@")
    return (user if len(user) <= 4 else "***" + user[-4:]) + at + domain


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        if not hasattr(record, "ctx"):
            record.ctx = None
        if not hasattr(record, "event"):
            record.event = None
        return True


class JsonFormatter(logging.Formatter):
    """Satu objek JSON per baris: mudah di-grep, di-parse jq, atau dikirim ke Loki/ELK."""

    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "msg": record.getMessage(),
        }
        if getattr(record, "event", None):
            out["event"] = record.event
        if getattr(record, "ctx", None):
            out["ctx"] = record.ctx
        if record.exc_info:
            out["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            out["exc"] = self.formatException(record.exc_info)
        try:
            return json.dumps(out, ensure_ascii=False, default=str)
        except Exception:  # jangan sampai logging sendiri yang membuat aplikasi gagal
            return json.dumps({"ts": out["ts"], "level": "ERROR", "logger": "logging",
                               "msg": f"gagal memformat log dari {record.name}"})


class TextFormatter(logging.Formatter):
    def __init__(self):
        super().__init__("%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        ctx = getattr(record, "ctx", None)
        if ctx:
            line += " | " + " ".join(f"{k}={v}" for k, v in ctx.items())
        return line


def _file_handler(path: Path, level: int, retention: int) -> logging.Handler:
    h = logging.handlers.TimedRotatingFileHandler(path, when="midnight", backupCount=retention,
                                                  encoding="utf-8", delay=True)
    h.setLevel(level)
    h.setFormatter(JsonFormatter())
    return h


def setup_logging(level: str | None = None, log_dir: str | None = None) -> None:
    """Pasang handler sekali saja (aman dipanggil berulang, mis. dari app dan script)."""
    global _configured
    if _configured:
        return
    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    lvl = getattr(logging, level_name, logging.INFO)
    raw_dir = os.getenv("LOG_DIR", "logs") if log_dir is None else log_dir
    retention = int(os.getenv("LOG_RETENTION_DAYS", "30"))

    root = logging.getLogger()
    root.setLevel(lvl)
    for h in list(root.handlers):  # buang handler bawaan (mis. basicConfig) agar tidak dobel
        root.removeHandler(h)

    ctx_filter = _ContextFilter()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(JsonFormatter() if os.getenv("LOG_CONSOLE_FORMAT", "text") == "json" else TextFormatter())
    handlers: list[logging.Handler] = [console]

    file_error = None
    if raw_dir and raw_dir != "-":
        path = Path(raw_dir) if Path(raw_dir).is_absolute() else ROOT / raw_dir
        try:
            path.mkdir(parents=True, exist_ok=True)
            handlers.append(_file_handler(path / "app.log", lvl, retention))
            handlers.append(_file_handler(path / "error.log", logging.ERROR, retention))
            activity_h = _file_handler(path / "activity.log", logging.INFO, retention)
            activity_h.addFilter(logging.Filter("activity"))
            handlers.append(activity_h)
        except OSError as e:  # mis. folder read-only di container: tetap jalan dengan console saja
            file_error = f"{path}: {e}"

    for h in handlers:
        h.addFilter(ctx_filter)
        root.addHandler(h)

    # Library yang terlalu "berisik" di level INFO/DEBUG
    for noisy in ("httpx", "httpcore", "openai", "urllib3", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.captureWarnings(True)
    _configured = True
    if file_error:
        logging.getLogger("logging").warning("file log tidak bisa dibuat, hanya console: %s", file_error)


def activity(event: str, level: int = logging.INFO, **fields) -> None:
    """Catat satu aktivitas bisnis ke logs/activity.log (dan app.log).

    activity("message_in", channel="waha", wa=mask_id(wa_id), length=len(text))
    """
    _activity.log(level, event, extra={"event": event, "ctx": fields or None})
