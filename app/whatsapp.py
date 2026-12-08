"""Integrasi WhatsApp Business Cloud API (Meta).

- verify_signature : memastikan webhook benar-benar dari Meta (header X-Hub-Signature-256).
- parse_incoming   : ambil pesan teks dari payload webhook.
- send_text        : balasan dalam jendela 24 jam setelah nasabah mengirim pesan.
- send_template    : pesan keluar (mis. pengingat tagihan) WAJIB memakai template yang disetujui.
Tanpa WHATSAPP_TOKEN, pesan hanya dicetak ke log (mode demo).
"""
import hashlib
import hmac
import logging
import os

import httpx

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
    message_id (wamid...) unik per pesan dan dipakai untuk dedup."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for m in change.get("value", {}).get("messages", []):
                if m.get("type") == "text":
                    out.append((m["id"], m["from"], m["text"]["body"]))
    return out


def _post(body: dict) -> dict:
    token, phone_id = os.getenv("WHATSAPP_TOKEN"), os.getenv("WHATSAPP_PHONE_NUMBER_ID")
    if not token or not phone_id:
        log.info("[DEMO] kirim WhatsApp: %s", body)
        return {"demo": True}
    r = httpx.post(f"{GRAPH}/{phone_id}/messages", json=body,
                   headers={"Authorization": f"Bearer {token}"}, timeout=15)
    r.raise_for_status()
    return r.json()


def send_text(to: str, text: str) -> dict:
    return _post({"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text}})


def send_template(to: str, template: str, params: list[str], lang: str = "id") -> dict:
    return _post({
        "messaging_product": "whatsapp", "to": to, "type": "template",
        "template": {"name": template, "language": {"code": lang},
                     "components": [{"type": "body", "parameters": [{"type": "text", "text": p} for p in params]}]},
    })
