"""FastAPI service: webhook WhatsApp + endpoint uji + job pengingat.

Jalankan:  uvicorn app.main:app --reload

Error handling & logging:
- Setiap request diberi request_id (header X-Request-ID masuk/keluar) dan dicatat di access log
  (method, path, status, durasi). request_id ikut di semua log turunan, termasuk background task.
- AppError (DatabaseError, JsonDataError, ExternalServiceError) dipetakan ke status 503/400/502 dengan
  respons JSON seragam {"error", "message", "request_id"}; error tak terduga -> 500 tanpa detail internal.
"""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from app import error_sink, jsonio, rag, waha, whatsapp
from app.assistant import CollectionAssistant, guest_mode, reminder_text
from app.errors import AppError
from app.logging_setup import activity, mask_id, new_request_id, request_id_var, setup_logging
from app.store import Store

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
setup_logging()
log = logging.getLogger("app")
access_log = logging.getLogger("app.access")


def build_assistant(client=None, store: Store | None = None) -> CollectionAssistant:
    if client is None:
        from openai import OpenAI  # DeepSeek & Azure OpenAI kompatibel dengan SDK OpenAI

        if not os.getenv("LLM_API_KEY"):
            log.warning("LLM_API_KEY belum diisi di .env — /chat dan webhook akan gagal memanggil LLM.")
        client = OpenAI(api_key=os.getenv("LLM_API_KEY") or "missing",
                        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"))
    if store is None:
        url = os.getenv("DATABASE_URL") or os.getenv("DB_PATH", str(ROOT / "data" / "collection.db"))
        store = Store(url)
        if store.is_pg:
            log.info("Database: PostgreSQL")
            if not store.query("SELECT 1 FROM nasabah LIMIT 1"):
                log.warning("Tabel nasabah kosong. Jalankan: python -m scripts.import_core_banking")
        else:
            log.info("Database: SQLite (%s)", url)
            store.seed_demo()
    retriever = rag.build_retriever(store, rag.build_embedder())
    log.info("RAG: %s", rag.describe(retriever))
    return CollectionAssistant(client, store, retriever)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "assistant"):  # test bisa menyuntikkan assistant palsu
        try:
            app.state.assistant = build_assistant()
        except Exception:
            log.critical("aplikasi gagal start", exc_info=True)
            raise
    _start_error_log(app)
    log.info("aplikasi siap menerima request")
    yield
    log.info("aplikasi berhenti")
    error_sink.uninstall()  # tulis sisa antrean error_log


def _start_error_log(app: FastAPI) -> None:
    """Salin log ERROR ke tabel error_log (app/error_sink.py) + hapus baris yang sudah lewat masa simpan."""
    if not error_sink.enabled():
        log.info("tabel error_log nonaktif (ERROR_LOG_DB=off); error hanya di logs/error.log")
        return
    store = getattr(app.state, "error_log_store", None) or app.state.assistant.store
    error_sink.install(store)
    days = int(os.getenv("ERROR_LOG_RETENTION_DAYS", "90"))
    try:
        deleted = store.purge_error_log(days)
        if deleted:
            log.info("error_log: %d baris lebih tua dari %d hari dihapus", deleted, days)
    except Exception:
        log.warning("gagal membersihkan error_log lama", exc_info=True)


app = FastAPI(title="WA Collection Assistant (demo)", lifespan=lifespan)


# ---------------------------------------------------------------- request id + access log
@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = (request.headers.get("X-Request-ID") or "")[:64] or new_request_id()
    token = request_id_var.set(rid)
    start = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception:  # error tak terduga: tangani di sini agar request_id masih tersedia
            log.exception("error tak terduga di %s %s", request.method, request.url.path)
            response = JSONResponse(_error_body("internal_error", AppError.public_message), status_code=500)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        ms = round((time.perf_counter() - start) * 1000, 1)
        level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
        if request.url.path != "/health" or status != 200:  # healthcheck tiap 10 detik: jangan banjiri log
            access_log.log(level, "%s %s -> %d (%.0f ms)", request.method, request.url.path, status, ms,
                           extra={"ctx": {"method": request.method, "path": request.url.path, "status": status,
                                          "ms": ms, "client": request.client.host if request.client else None}})
        return response
    finally:
        request_id_var.reset(token)


# ---------------------------------------------------------------- exception handler global
def _error_body(code: str, message: str) -> dict:
    return {"error": code, "message": message, "request_id": request_id_var.get()}


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    level = logging.WARNING if exc.status_code < 500 else logging.ERROR
    log.log(level, "%s di %s %s: %s", type(exc).__name__, request.method, request.url.path, exc.message,
            extra={"ctx": {"code": exc.code, **exc.context}})
    # JsonDataError aman ditampilkan (posisi baris/kolom membantu pengirim); error lain disamarkan.
    message = exc.message if exc.status_code < 500 else exc.public_message
    return JSONResponse(_error_body(exc.code, message), status_code=exc.status_code)


@app.get("/health")
def health(request: Request):
    """Liveness + cek database. 503 bila database tidak bisa diakses (dipakai Docker HEALTHCHECK)."""
    assistant = getattr(request.app.state, "assistant", None)
    db_ok = assistant.store.ping() if assistant else False
    if not db_ok:
        log.error("health check: database tidak dapat diakses")
        return JSONResponse({"ok": False, "db": "down"}, status_code=503)
    return {"ok": True, "db": "ok"}


# ---------------------------------------------------------------- uji RAG (tanpa LLM)
@app.get("/rag/search")
def rag_search(request: Request, q: str = Query(min_length=2, max_length=300), k: int = 3):
    """Lihat chunk apa yang ditemukan retriever untuk sebuah pertanyaan (debug/UAT, tanpa LLM)."""
    retriever = request.app.state.assistant.retriever
    return {"retriever": json.loads(rag.describe(retriever)),
            "hits": [{"citation": h.chunk.citation, "id": h.chunk.id, "score": h.score,
                      "signals": h.signals, "text": h.chunk.text} for h in retriever.search(q, k)]}


# ---------------------------------------------------------------- webhook Meta
@app.get("/webhook", response_class=PlainTextResponse)
def verify_webhook(mode: str = Query(alias="hub.mode"), token: str = Query(alias="hub.verify_token"),
                   challenge: str = Query(alias="hub.challenge")):
    """Dipanggil Meta sekali saat webhook didaftarkan."""
    if mode == "subscribe" and token == os.getenv("WHATSAPP_VERIFY_TOKEN", "demo-verify-token"):
        return challenge
    raise HTTPException(403, "verify token salah")


@app.post("/webhook")
async def receive_webhook(request: Request, background: BackgroundTasks):
    raw = await request.body()
    if not whatsapp.verify_signature(raw, request.headers.get("X-Hub-Signature-256"),
                                     os.getenv("WHATSAPP_APP_SECRET", "")):
        log.warning("webhook Meta ditolak: signature tidak valid",
                    extra={"ctx": {"client": request.client.host if request.client else None}})
        activity("webhook_rejected", logging.WARNING, channel="cloud_api", reason="bad_signature")
        raise HTTPException(401, "signature tidak valid")
    assistant: CollectionAssistant = request.app.state.assistant
    payload = jsonio.loads(raw, source="webhook Meta", expect=dict)  # rusak -> 400 (JsonDataError)
    diterima = duplikat = 0
    for message_id, wa_id, text in whatsapp.parse_incoming(payload):
        # Idempoten: Meta bisa mengirim ulang webhook yang sama. Klaim message_id dulu (atomik di DB);
        # kalau sudah pernah diklaim, abaikan supaya LLM tidak dipanggil dan balasan tidak terkirim dua kali.
        if not assistant.store.claim_message(message_id, wa_id):
            duplikat += 1
            log.info("webhook duplikat diabaikan: %s", message_id)
            continue
        diterima += 1
        # Balas 200 secepatnya ke Meta; proses LLM di background agar webhook tidak timeout/di-retry.
        background.add_task(handle_message, assistant, message_id, wa_id, text)
    activity("webhook_received", channel="cloud_api", diterima=diterima, duplikat=duplikat)
    return {"status": "received", "diterima": diterima, "duplikat": duplikat}


def handle_message(assistant: CollectionAssistant, message_id: str, wa_id: str, text: str,
                   send=None, to: str | None = None) -> None:
    """Proses satu pesan lalu kirim balasan. send/to: channel pengirim (default Cloud API ke wa_id)."""
    send, to = send or whatsapp.send_text, to or wa_id
    start = time.perf_counter()
    stage = "reply"
    try:
        answer = assistant.reply(wa_id, text)
        stage = "send"
        send(to, answer)
    except Exception as e:
        ms = round((time.perf_counter() - start) * 1000)
        # AppError sudah dicatat detail di lapisan bawahnya; di sini cukup ringkas. Error lain: stack trace penuh.
        log.error("gagal memproses pesan %s dari %s pada tahap %s: %s: %s", message_id, mask_id(wa_id), stage,
                  type(e).__name__, e, exc_info=not isinstance(e, AppError))
        activity("message_failed", logging.ERROR, message_id=message_id, wa=mask_id(wa_id), stage=stage,
                 error=type(e).__name__, ms=ms)
        _finish(assistant, message_id, ok=False)
        if stage == "reply":  # bila channel kirimnya yang gagal, pesan maaf pasti gagal juga: tidak usah dicoba
            try:
                send(to, "Mohon maaf, sedang ada gangguan. Silakan coba lagi beberapa saat lagi.")
            except Exception as e2:
                log.error("pesan gangguan juga gagal terkirim ke %s: %s", mask_id(wa_id), e2)
        return
    _finish(assistant, message_id, ok=True)
    activity("message_done", message_id=message_id, wa=mask_id(wa_id),
             ms=round((time.perf_counter() - start) * 1000))


def _finish(assistant: CollectionAssistant, message_id: str, ok: bool) -> None:
    """Tandai status pesan; kegagalan DB di sini hanya dicatat (balasan sudah/tidak terkirim, tidak bisa diulang)."""
    try:
        assistant.store.finish_message(message_id, ok=ok)
    except Exception:
        log.error("gagal menandai status pesan %s (ok=%s)", message_id, ok, exc_info=True)


# ---------------------------------------------------------------- webhook WAHA (uji internal)
@app.post("/waha/webhook")
async def receive_waha(request: Request, background: BackgroundTasks):
    """Event dari WAHA (self-hosted). Logika asisten, tools, dedup, dan audit sama dengan /webhook."""
    raw = await request.body()
    if not waha.verify_hmac(raw, request.headers.get("X-Webhook-Hmac"), os.getenv("WAHA_WEBHOOK_SECRET", "")):
        log.warning("webhook WAHA ditolak: HMAC tidak valid",
                    extra={"ctx": {"client": request.client.host if request.client else None}})
        activity("webhook_rejected", logging.WARNING, channel="waha", reason="bad_hmac")
        raise HTTPException(401, "hmac tidak valid")
    assistant: CollectionAssistant = request.app.state.assistant
    event = jsonio.loads(raw, source="webhook WAHA", expect=dict, allow_empty=True)  # rusak -> 400
    diterima = duplikat = 0
    for message_id, chat_id, text in waha.parse_incoming(event):
        wa_id = waha.resolve_wa_id(chat_id)
        if not wa_id:
            log.info("pengirim WAHA %s tidak bisa diterjemahkan ke nomor HP", mask_id(chat_id))
            assistant.store.audit(chat_id[-8:], "waha_unresolved_sender")
            if not guest_mode():
                continue
            # Nomor disembunyikan (@lid): layani sebagai tamu (RAG saja). chat_id tidak pernah cocok
            # dengan wa_id nasabah (angka saja), jadi tidak bisa membuka data nasabah mana pun.
            wa_id = chat_id
        if not assistant.store.claim_message(f"waha:{message_id}", wa_id):
            duplikat += 1
            continue
        diterima += 1
        background.add_task(handle_message, assistant, f"waha:{message_id}", wa_id, text,
                            send=waha.send_text, to=chat_id)
    activity("webhook_received", channel="waha", diterima=diterima, duplikat=duplikat)
    return {"status": "received", "diterima": diterima, "duplikat": duplikat}


# ---------------------------------------------------------------- uji lokal tanpa WhatsApp
class ChatIn(BaseModel):
    wa_id: str = Field(examples=["6281200000002"])
    text: str = Field(min_length=1, max_length=1000, examples=["Tagihan saya berapa?"])


@app.post("/chat")
def chat(body: ChatIn, request: Request):
    return {"reply": request.app.state.assistant.reply(body.wa_id, body.text)}


# ---------------------------------------------------------------- job pengingat (dipanggil cron)
@app.post("/jobs/reminders")
def run_reminders(request: Request, dalam_hari: int = Query(3, ge=0, le=60)):
    """Kirim pengingat. Satu nasabah gagal tidak menghentikan batch; yang gagal dilaporkan di 'failed'."""
    assistant: CollectionAssistant = request.app.state.assistant
    start = time.perf_counter()
    rows = assistant.store.pinjaman_jatuh_tempo(dalam_hari)  # DB gagal di sini -> 503, belum ada yang terkirim
    activity("reminder_job_start", dalam_hari=dalam_hari, target=len(rows))

    sent, failed = [], []
    for row in rows:
        to = row["wa_id"][-4:]
        try:
            text = reminder_text(row, date.today())
            whatsapp.send_template(row["wa_id"], "pengingat_angsuran", [text])
        except Exception as e:
            log.error("pengingat ke %s gagal: %s: %s", mask_id(row["wa_id"]), type(e).__name__, e,
                      exc_info=not isinstance(e, AppError))
            assistant.store.audit("system", "reminder_failed", {"wa": to, "error": type(e).__name__})
            failed.append({"to": to, "error": type(e).__name__})
            continue
        assistant.store.audit("system", "reminder_sent", {"wa": to})
        sent.append({"to": to, "text": text})

    activity("reminder_job_done", logging.WARNING if failed else logging.INFO, sent=len(sent),
             failed=len(failed), ms=round((time.perf_counter() - start) * 1000))
    return {"sent": len(sent), "failed": len(failed), "items": sent, "errors": failed}
