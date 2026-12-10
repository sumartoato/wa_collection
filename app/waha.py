"""Channel WhatsApp lewat WAHA (WhatsApp HTTP API, self-hosted) — untuk uji/demo internal.

Produksi untuk bank tetap memakai WhatsApp Business Cloud API resmi (app/whatsapp.py, /webhook).
WAHA login sebagai perangkat tertaut (scan QR) dan TIDAK resmi dari Meta: pakai nomor khusus.

- verify_hmac   : header X-Webhook-Hmac (HMAC-SHA512 atas body mentah, key = WAHA_WEBHOOK_SECRET).
- parse_incoming: ambil pesan teks 1-on-1 dari event "message"; grup, status, dan fromMe diabaikan.
- resolve_wa_id : chat id -> nomor 628xx. Pengirim bisa muncul sebagai ID @lid (nomor disembunyikan
                  WhatsApp); nomornya dicari lewat API WAHA /api/{session}/lids/{lid}.
- send_text     : POST /api/sendText dengan header X-Api-Key.
Tanpa WAHA_URL, balasan hanya dicetak ke log (mode demo).

Kegagalan HTTP saat kirim dicatat lalu dilempar sebagai ExternalServiceError.
"""
import hashlib
import hmac
import logging
import os
import time
from urllib.parse import quote

import httpx

from app.errors import ExternalServiceError
from app.logging_setup import activity, mask_id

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
    if not isinstance(event, dict) or event.get("event") != "message":
        return []
    p = event.get("payload") or {}
    if not isinstance(p, dict):
        log.warning("payload event WAHA bukan object, diabaikan")
        return []
    chat_id, body = p.get("from") or "", p.get("body") or ""
    if not isinstance(chat_id, str) or not isinstance(body, str):
        log.warning("event WAHA dengan tipe field tidak sesuai, diabaikan")
        return []
    text = body.strip()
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
        data = r.json() or {}
        pn = (data.get("pn") if isinstance(data, dict) else None) or ""
        return pn.partition("@")[0] or None
    except httpx.HTTPStatusError as e:
        log.warning("WAHA lids %s: gagal menerjemahkan %s ke nomor HP", e.response.status_code, mask_id(chat_id))
    except httpx.HTTPError as e:
        log.warning("WAHA tidak bisa dihubungi (%s) saat menerjemahkan %s", type(e).__name__, mask_id(chat_id))
    except (ValueError, AttributeError):
        log.warning("respons WAHA lids untuk %s tidak valid", mask_id(chat_id))
    return None


def send_text(chat_id: str, text: str) -> dict:
    url, key, session = _cfg()
    body = {"session": session, "chatId": chat_id, "text": text}
    to = mask_id(chat_id)
    if not url:
        log.info("[DEMO] kirim WAHA: %s", body)
        activity("wa_send", channel="waha", to=to, demo=True)
        return {"demo": True}
    start = time.perf_counter()
    try:
        r = httpx.post(f"{url}/api/sendText", json=body, headers={"X-Api-Key": key}, timeout=15)
        r.raise_for_status()
    except httpx.HTTPStatusError as e:
        ms = round((time.perf_counter() - start) * 1000)
        log.error("WAHA sendText %s: %s", e.response.status_code, e.response.text[:300],
                  extra={"ctx": {"to": to, "ms": ms, "status": e.response.status_code, "error": "HTTPStatusError"}})
        activity("wa_send_failed", logging.ERROR, channel="waha", to=to, status=e.response.status_code, ms=ms)
        raise ExternalServiceError("waha", f"HTTP {e.response.status_code}",
                                   context={"status": e.response.status_code}) from e
    except httpx.HTTPError as e:
        ms = round((time.perf_counter() - start) * 1000)
        log.error("WAHA tidak bisa dihubungi: %s", type(e).__name__,
                  extra={"ctx": {"to": to, "ms": ms, "error": type(e).__name__}})
        activity("wa_send_failed", logging.ERROR, channel="waha", to=to, error=type(e).__name__, ms=ms)
        raise ExternalServiceError("waha", type(e).__name__) from e
    activity("wa_send", channel="waha", to=to, ms=round((time.perf_counter() - start) * 1000))
    try:
        return r.json() if r.content else {}
    except ValueError:
        log.warning("respons WAHA sendText bukan JSON (pesan tetap terkirim)")
        return {}
