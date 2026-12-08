"""FastAPI service: webhook WhatsApp + endpoint uji + job pengingat.

Jalankan:  uvicorn app.main:app --reload
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app import whatsapp
from app.assistant import CollectionAssistant, reminder_text
from app.rag import PolicyIndex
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
    return CollectionAssistant(client, store, PolicyIndex(ROOT / "data" / "kebijakan_collection.md"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "assistant"):  # test bisa menyuntikkan assistant palsu
        app.state.assistant = build_assistant()
    yield


app = FastAPI(title="WA Collection Assistant (demo)", lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": True}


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


def handle_message(assistant: CollectionAssistant, message_id: str, wa_id: str, text: str) -> None:
    try:
        whatsapp.send_text(wa_id, assistant.reply(wa_id, text))
        assistant.store.finish_message(message_id, ok=True)
    except Exception:
        log.exception("gagal memproses pesan dari %s", wa_id[-4:])
        assistant.store.finish_message(message_id, ok=False)
        whatsapp.send_text(wa_id, "Mohon maaf, sedang ada gangguan. Silakan coba lagi beberapa saat lagi.")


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
