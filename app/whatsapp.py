"""Integrasi WhatsApp Business Cloud API (Meta).

- verify_signature : memastikan webhook benar-benar dari Meta (header X-Hub-Signature-256).
- parse_incoming   : ambil pesan teks dari payload webhook.
- send_text        : balasan dalam jendela 24 jam setelah nasabah mengirim pesan.
- send_template    : pesan keluar (mis. pengingat tagihan) WAJIB memakai template yang disetujui.
Tanpa WHATSAPP_TOKEN, pesan hanya dicetak ke log (mode demo).

Kegagalan HTTP (timeout, koneksi, status 4xx/5xx) dicatat lalu dilempar sebagai ExternalServiceError.
"""
import hashlib
import hmac
import logging
import os
import time

import httpx

from app.errors import ExternalServiceError
from app.logging_setup import activity, mask_id

log = logging.getLogger("whatsapp")
GRAPH = "https://graph.facebook.com/v21.0"


def verify_signature(raw_body: bytes, header: str | None, app_secret: str) -> bool:
    if not app_secret:  # mode demo: tidak ada app secret
        return True
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def parse_incoming(payload: dict) -> list[tuple[str, str, str]]:
    """Return [(message_id, wa_id, text), ...]. Status update (delivered/read) dan non-teks diabaikan.
    message_id (wamid...) unik per pesan dan dipakai untuk dedup.
    Struktur yang tidak sesuai (field hilang / tipe salah) dilewati per pesan dan dicatat, bukan error 500."""
    out = []
    if not isinstance(payload, dict):
        log.warning("payload webhook bukan object JSON, diabaikan")
        return out
    for entry in payload.get("entry") or []:
        for change in (entry.get("changes") or []) if isinstance(entry, dict) else []:
            value = change.get("value") if isinstance(change, dict) else None
            for m in (value.get("messages") or []) if isinstance(value, dict) else []:
                if not isinstance(m, dict) or m.get("type") != "text":
                    continue
                try:
                    out.append((str(m["id"]), str(m["from"]), str(m["text"]["body"])))
                except (KeyError, TypeError):
                    log.warning("pesan webhook Meta tidak lengkap, dilewati",
                                extra={"ctx": {"keys": sorted(m)}})
    return out


def _post(body: dict) -> dict:
    token, phone_id = os.getenv("WHATSAPP_TOKEN"), os.getenv("WHATSAPP_PHONE_NUMBER_ID")
    to, kind = mask_id(body.get("to")), body.get("type")
    if not token or not phone_id:
        log.info("[DEMO] kirim WhatsApp: %s", body)
        activity("wa_send", channel="cloud_api", to=to, type=kind, demo=True)
        return {"demo": True}
    start = time.perf_counter()
    try:
        r = httpx.post(f"{GRAPH}/{phone_id}/messages", json=body,
                       headers={"Authorization": f"Bearer {token}"}, timeout=15)
        r.raise_for_status()
        data = r.json() if r.content else {}
    except httpx.HTTPStatusError as e:
        ms = round((time.perf_counter() - start) * 1000)
        log.error("WhatsApp Cloud API %s: %s", e.response.status_code, e.response.text[:300],
                  extra={"ctx": {"to": to, "type": kind, "ms": ms, "status": e.response.status_code,
                                 "error": "HTTPStatusError"}})
        activity("wa_send_failed", logging.ERROR, channel="cloud_api", to=to, status=e.response.status_code, ms=ms)
        raise ExternalServiceError("whatsapp", f"HTTP {e.response.status_code}",
                                   context={"status": e.response.status_code}) from e
    except httpx.HTTPError as e:  # timeout, DNS, koneksi ditolak
        ms = round((time.perf_counter() - start) * 1000)
        log.error("WhatsApp Cloud API tidak bisa dihubungi: %s", type(e).__name__,
                  extra={"ctx": {"to": to, "ms": ms, "error": type(e).__name__}})
        activity("wa_send_failed", logging.ERROR, channel="cloud_api", to=to, error=type(e).__name__, ms=ms)
        raise ExternalServiceError("whatsapp", type(e).__name__) from e
    except ValueError as e:  # respons bukan JSON
        log.warning("respons WhatsApp Cloud API bukan JSON")
        raise ExternalServiceError("whatsapp", "respons bukan JSON") from e
    activity("wa_send", channel="cloud_api", to=to, type=kind, ms=round((time.perf_counter() - start) * 1000))
    return data


def send_text(to: str, text: str) -> dict:
    return _post({"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text}})


def send_template(to: str, template: str, params: list[str], lang: str = "id") -> dict:
    return _post({
        "messaging_product": "whatsapp", "to": to, "type": "template",
        "template": {"name": template, "language": {"code": lang},
                     "components": [{"type": "body", "parameters": [{"type": "text", "text": p} for p in params]}]},
    })
