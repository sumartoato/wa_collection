"""Channel WhatsApp lewat WAHA (WhatsApp HTTP API, self-hosted) — untuk uji/demo internal.

Produksi untuk bank tetap memakai WhatsApp Business Cloud API resmi (app/whatsapp.py, /webhook).
WAHA login sebagai perangkat tertaut (scan QR) dan TIDAK resmi dari Meta: pakai nomor khusus.

- verify_hmac   : header X-Webhook-Hmac (HMAC-SHA512 atas body mentah, key = WAHA_WEBHOOK_SECRET).
- parse_incoming: ambil pesan teks 1-on-1 dari event "message"; grup, status, dan fromMe diabaikan.
- resolve_wa_id : chat id -> nomor 628xx. Pengirim bisa muncul sebagai ID @lid (nomor disembunyikan
                  WhatsApp); nomornya dicari lewat API WAHA /api/{session}/lids/{lid}.
- send_text     : POST /api/sendText dengan header X-Api-Key.
Tanpa WAHA_URL, balasan hanya dicetak ke log (mode demo).
"""
import hashlib
import hmac
import logging
import os
from urllib.parse import quote

import httpx

log = logging.getLogger("waha")


def _cfg() -> tuple[str, str, str]:
    return (os.getenv("WAHA_URL", "").rstrip("/"), os.getenv("WAHA_API_KEY", ""),
            os.getenv("WAHA_SESSION", "default"))


def verify_hmac(raw_body: bytes, header: str | None, secret: str) -> bool:
    if not secret:  # mode demo
        return True
    if not header:
        return False
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha512).hexdigest()
    return hmac.compare_digest(expected, header.strip().lower())


def parse_incoming(event: dict) -> list[tuple[str, str, str]]:
    """Return [(message_id, chat_id, text)] untuk pesan teks pribadi yang masuk."""
    if event.get("event") != "message":
        return []
    p = event.get("payload") or {}
    chat_id, text = p.get("from", ""), (p.get("body") or "").strip()
    if p.get("fromMe") or not text or p.get("hasMedia"):
        return []
    if not chat_id.endswith(("@c.us", "@s.whatsapp.net", "@lid")):  # @g.us grup, status@broadcast
        return []
    return [(p.get("id") or event.get("id", ""), chat_id, text)]


def resolve_wa_id(chat_id: str) -> str | None:
    """'6281234@c.us' -> '6281234'. ID @lid diterjemahkan lewat WAHA; None bila tidak bisa."""
    user, _, domain = chat_id.partition("@")
    if domain in ("c.us", "s.whatsapp.net"):
        return user.split(":")[0]
    url, key, session = _cfg()
    if domain != "lid" or not url:
        return None
    try:
        r = httpx.get(f"{url}/api/{session}/lids/{quote(chat_id)}",
                      headers={"X-Api-Key": key}, timeout=10)
        r.raise_for_status()
        pn = (r.json() or {}).get("pn") or ""
        return pn.partition("@")[0] or None
    except Exception:
        log.warning("gagal menerjemahkan %s ke nomor HP", chat_id[-8:])
        return None


def send_text(chat_id: str, text: str) -> dict:
    url, key, session = _cfg()
    body = {"session": session, "chatId": chat_id, "text": text}
    if not url:
        log.info("[DEMO] kirim WAHA: %s", body)
        return {"demo": True}
    r = httpx.post(f"{url}/api/sendText", json=body, headers={"X-Api-Key": key}, timeout=15)
    r.raise_for_status()
    return r.json() if r.content else {}
