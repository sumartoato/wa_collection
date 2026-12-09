"""FastAPI service: webhook WhatsApp + endpoint uji + job pengingat.

Jalankan:  uvicorn app.main:app --reload
"""
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app import waha, whatsapp
from app.assistant import CollectionAssistant, guest_mode, reminder_text
from app import rag
from app.store import Store

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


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
        app.state.assistant = build_assistant()
    yield


app = FastAPI(title="WA Collection Assistant (demo)", lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": True}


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
        raise HTTPException(401, "signature tidak valid")
    assistant: CollectionAssistant = request.app.state.assistant
    diterima = duplikat = 0
    for message_id, wa_id, text in whatsapp.parse_incoming(await request.json()):
        # Idempoten: Meta bisa mengirim ulang webhook yang sama. Klaim message_id dulu (atomik di DB);
        # kalau sudah pernah diklaim, abaikan supaya LLM tidak dipanggil dan balasan tidak terkirim dua kali.
        if not assistant.store.claim_message(message_id, wa_id):
            duplikat += 1
            log.info("webhook duplikat diabaikan: %s", message_id)
            continue
        diterima += 1
        # Balas 200 secepatnya ke Meta; proses LLM di background agar webhook tidak timeout/di-retry.
        background.add_task(handle_message, assistant, message_id, wa_id, text)
    return {"status": "received", "diterima": diterima, "duplikat": duplikat}


def handle_message(assistant: CollectionAssistant, message_id: str, wa_id: str, text: str,
                   send=None, to: str | None = None) -> None:
    """Proses satu pesan lalu kirim balasan. send/to: channel pengirim (default Cloud API ke wa_id)."""
    send, to = send or whatsapp.send_text, to or wa_id
    try:
        send(to, assistant.reply(wa_id, text))
        assistant.store.finish_message(message_id, ok=True)
    except Exception:
        log.exception("gagal memproses pesan dari %s", wa_id[-4:])
        assistant.store.finish_message(message_id, ok=False)
        send(to, "Mohon maaf, sedang ada gangguan. Silakan coba lagi beberapa saat lagi.")


# ---------------------------------------------------------------- webhook WAHA (uji internal)
@app.post("/waha/webhook")
async def receive_waha(request: Request, background: BackgroundTasks):
    """Event dari WAHA (self-hosted). Logika asisten, tools, dedup, dan audit sama dengan /webhook."""
    raw = await request.body()
    if not waha.verify_hmac(raw, request.headers.get("X-Webhook-Hmac"), os.getenv("WAHA_WEBHOOK_SECRET", "")):
        raise HTTPException(401, "hmac tidak valid")
    assistant: CollectionAssistant = request.app.state.assistant
    diterima = duplikat = 0
    for message_id, chat_id, text in waha.parse_incoming(json.loads(raw or b"{}")):
        wa_id = waha.resolve_wa_id(chat_id)
        if not wa_id:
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
def run_reminders(request: Request, dalam_hari: int = 3):
    assistant: CollectionAssistant = request.app.state.assistant
    from datetime import date

    sent = []
    for row in assistant.store.pinjaman_jatuh_tempo(dalam_hari):
        text = reminder_text(row, date.today())
        whatsapp.send_template(row["wa_id"], "pengingat_angsuran", [text])
        assistant.store.audit("system", "reminder_sent", {"wa": row["wa_id"][-4:]})
        sent.append({"to": row["wa_id"][-4:], "text": text})
    return {"sent": len(sent), "items": sent}
