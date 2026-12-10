"""Simulasi berbagai error untuk melihat bagaimana error ditangani dan dicatat di log.

    python -m scripts.simulate_errors
    docker compose exec app python -m scripts.simulate_errors    # di VPS

AMAN: memakai database SQLite di memori (data demo), LLM palsu, dan mode demo WhatsApp.
Tidak menyentuh database PostgreSQL, tidak memanggil LLM sungguhan, tidak mengirim WhatsApp sungguhan.

Error juga disalin ke tabel error_log. Default: tabel error_log di database memori simulasi
(ditampilkan di akhir, lalu hilang). Untuk menyimpannya ke tabel error_log database ASLI (DATABASE_URL/DB_PATH
di .env; hanya tabel error_log yang ditulisi, data nasabah tidak disentuh):
    python -m scripts.simulate_errors --simpan-ke-db
    python -m scripts.read_logs --db

Setiap skenario punya request_id tetap (sim-01-..., sim-02-..., dst.) supaya mudah dicari di log:
    python -m scripts.read_logs --file error
    python -m scripts.read_logs --request-id sim-04
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
_ENV = {**dotenv_values(ROOT / ".env"), **os.environ}
REAL_DB_URL = _ENV.get("DATABASE_URL") or _ENV.get("DB_PATH") or str(ROOT / "data" / "collection.db")

# Paksa mode aman SEBELUM app di-import (load_dotenv tidak menimpa variabel yang sudah di-set).
os.environ.update({
    "DATABASE_URL": "", "DB_PATH": ":memory:", "EMBEDDING_PROVIDER": "none",
    "WHATSAPP_TOKEN": "", "WHATSAPP_PHONE_NUMBER_ID": "", "WHATSAPP_APP_SECRET": "",
    "WAHA_URL": "", "WAHA_WEBHOOK_SECRET": "", "GUEST_MODE": "off", "ERROR_LOG_DB": "on",
})
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app import error_sink, jsonio, waha  # noqa: E402
from app.errors import AppError  # noqa: E402
from app.logging_setup import ROOT as LOG_ROOT, request_id_var  # noqa: E402
from app.main import app, build_assistant  # noqa: E402
from app.store import Store  # noqa: E402

NASABAH = "6281200000002"  # Bapak Joko (data demo)


class LLMMati:
    """Meniru SDK OpenAI yang selalu timeout."""

    def __init__(self):
        self.chat = type("Chat", (), {"completions": self})()

    def create(self, **kw):
        raise TimeoutError("LLM tidak merespons dalam 60 detik (simulasi)")


def payload(wa_id: str, body: str, msg_id: str) -> dict:
    return {"entry": [{"changes": [{"value": {"messages": [
        {"id": msg_id, "from": wa_id, "type": "text", "text": {"body": body}}]}}]}]}


def run_with_rid(rid: str, fn):
    """Jalankan kode non-HTTP dengan request_id tertentu (agar bisa dicari di log)."""
    token = request_id_var.set(rid)
    try:
        return fn()
    except AppError as e:
        return f"{type(e).__name__}: {e.message}"
    finally:
        request_id_var.reset(token)
        error_sink.flush()  # tulis ke error_log sekarang (urutan & kondisi database deterministik)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simpan-ke-db", action="store_true",
                    help="tulis error ke tabel error_log database asli (.env), bukan database memori")
    args = ap.parse_args()

    assistant = build_assistant(client=LLMMati())
    app.state.assistant = assistant
    store = assistant.store
    error_store = Store(REAL_DB_URL) if args.simpan_ke_db else store
    app.state.error_log_store = error_store
    sebelum = error_store.error_logs(limit=1)
    id_awal = sebelum[0]["id"] if sebelum else 0
    hasil = []

    with TestClient(app) as c:
        def http(rid, desc, method, url, **kw):
            r = c.request(method, url, headers={"X-Request-ID": rid}, **kw)
            error_sink.flush()
            hasil.append((rid, desc, f"HTTP {r.status_code} {r.text[:110]}"))

        # 1. Body webhook bukan JSON valid -> 400 (WARNING, tidak masuk error.log)
        http("sim-01-json-rusak", "Webhook dengan JSON rusak", "POST", "/webhook", content=b'{"entry": [')

        # 2. LLM timeout saat nasabah bertanya lewat /chat -> 502
        http("sim-02-llm-timeout", "LLM timeout (endpoint /chat)", "POST", "/chat",
             json={"wa_id": NASABAH, "text": "tagihan saya berapa?"})

        # 3. LLM timeout saat memproses pesan WhatsApp (background) -> pesan 'failed' + pesan maaf ke nasabah
        http("sim-03-pesan-gagal", "Pesan WhatsApp gagal diproses (LLM mati)", "POST", "/webhook",
             json=payload(NASABAH, "tagihan saya?", "wamid.SIM03"))

        # 4. Database tidak bisa diakses (path SQLite yang tidak ada) -> 503, audit masuk AUDIT_FALLBACK
        mem, url = store._mem, store.url
        store._mem, store.url = None, str(Path(tempfile.gettempdir()) / "folder_tidak_ada" / "x" / "db.sqlite")
        try:
            http("sim-04-db-mati", "Database mati saat webhook masuk", "POST", "/webhook",
                 json=payload(NASABAH, "halo", "wamid.SIM04"))
            http("sim-05-health", "Health check saat database mati", "GET", "/health")
            hasil.append(("sim-06-audit", "Audit gagal disimpan (fallback ke log)", run_with_rid(
                "sim-06-audit", lambda: store.audit(NASABAH, "promise_to_pay", {"jumlah": 2_000_000}) or
                "tidak melempar exception; dicatat sebagai AUDIT_FALLBACK")))
        finally:
            store._mem, store.url = mem, url

        # 7. Error tak terduga (bug) di kode -> 500 tanpa detail internal
        asli = assistant.retriever.search
        assistant.retriever.search = lambda q, k=3: 1 / 0
        try:
            http("sim-07-bug", "Error tak terduga (ZeroDivisionError)", "GET", "/rag/search", params={"q": "denda"})
        finally:
            assistant.retriever.search = asli

        # 8. WAHA tidak bisa dihubungi (port tertutup) -> ExternalServiceError
        os.environ["WAHA_URL"] = "http://127.0.0.1:9"
        try:
            hasil.append(("sim-08-waha", "Kirim WhatsApp via WAHA gagal (koneksi ditolak)",
                          run_with_rid("sim-08-waha", lambda: waha.send_text(f"{NASABAH}@c.us", "halo"))))
        finally:
            os.environ["WAHA_URL"] = ""

        # 9. File JSON rusak & file JSON tidak ada
        with tempfile.TemporaryDirectory() as d:
            rusak = Path(d) / "cases.json"
            rusak.write_text('[{"q": "denda"},]', encoding="utf-8")
            hasil.append(("sim-09-file-json", "Membaca file JSON rusak",
                          run_with_rid("sim-09-file-json", lambda: jsonio.load_file(rusak, expect=list))))
            hasil.append(("sim-10-file-hilang", "Membaca file JSON yang tidak ada",
                          run_with_rid("sim-10-file-hilang", lambda: jsonio.load_file(Path(d) / "tidak_ada.json"))))
    del app.state.assistant, app.state.error_log_store

    log_dir = os.getenv("LOG_DIR", "logs")
    log_path = Path(log_dir) if Path(log_dir).is_absolute() else LOG_ROOT / log_dir
    print("\n" + "=" * 100)
    print("HASIL SIMULASI ERROR")
    print("=" * 100)
    for rid, desc, out in hasil:
        print(f"[{rid}] {desc}\n    -> {out}")
    print("\nLog tersimpan di:", log_path)
    for name in ("error.log", "app.log", "activity.log"):
        f = log_path / name
        print(f"  - {f}  ({f.stat().st_size:,} byte)" if f.exists() else f"  - {f}  (belum ada)")
    baru = [r for r in error_store.error_logs(limit=500) if r["id"] > id_awal]
    db_label = (f"DATABASE ASLI ({error_store.backend})" if args.simpan_ke_db
                else "database memori simulasi (hilang setelah script selesai)")
    print(f"\nTabel error_log di {db_label}: {len(baru)} baris baru")
    per_rid: dict[str, int] = {}
    for r in baru:
        per_rid[r["request_id"] or "-"] = per_rid.get(r["request_id"] or "-", 0) + 1
    for rid, _, _ in hasil:
        n = per_rid.get(rid, 0)
        note = "" if n else "  <- tidak ada di tabel (lihat error.log)"
        if not n and rid.startswith(("sim-04", "sim-05", "sim-06")) and not args.simpan_ke_db:
            note = "  <- database sedang mati, jadi error ini HANYA ada di logs/error.log"
        if not n and rid.startswith("sim-01"):
            note = "  <- hanya WARNING (bukan ERROR), tidak disalin ke tabel"
        print(f"  {rid:<22} {n} baris{note}")

    print("\nCara membaca:")
    print("  python -m scripts.read_logs --file error           # semua error")
    print("  python -m scripts.read_logs --request-id sim-04    # telusuri satu kejadian di semua file")
    print("  python -m scripts.read_logs --file error --detail  # lengkap dengan stack trace")
    print("  python -m scripts.read_logs --db                   # dari tabel error_log (database asli)")
    print("  SQL: SELECT waktu, logger, error_type, message FROM error_log ORDER BY id DESC LIMIT 20;")


if __name__ == "__main__":
    main()
