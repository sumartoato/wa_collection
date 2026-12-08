"""Test tanpa API key: LLM diganti klien palsu yang membalas sesuai skrip."""
import hashlib
import os
import hmac
import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from app import whatsapp
from app.assistant import CollectionAssistant
from app.main import app
from app.rag import PolicyIndex
from app.store import Store

ROOT = Path(__file__).resolve().parent.parent
TODAY = date.today()


class FakeLLM:
    """Meniru client.chat.completions.create dari SDK OpenAI."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return NS(choices=[NS(message=self.script.pop(0))])


def tool_call(name, args, cid="c1"):
    return NS(content="", tool_calls=[NS(id=cid, function=NS(name=name, arguments=json.dumps(args)))])


def text(t):
    return NS(content=t, tool_calls=None)


def make(script):
    store = Store(":memory:")
    store.seed_demo(TODAY)
    llm = FakeLLM(script)
    return CollectionAssistant(llm, store, PolicyIndex(ROOT / "data" / "kebijakan_collection.md")), llm


# ------------------------------------------------------------------ tools & aturan
def test_cek_tagihan_hitung_denda():
    a, _ = make([])
    out = a.cek_tagihan(2, TODAY)  # Joko: telat 12 hari, tunggakan 2.000.000
    assert "terlambat 12 hari" in out
    assert "denda Rp 24.000" in out  # 2.000.000 x 0,1% x 12
    assert "******5602" in out and "0012345602" not in out  # nomor rekening disamarkan


def test_janji_bayar_maks_7_hari():
    a, _ = make([])
    joko = a.store.nasabah_by_wa("6281200000002")
    ok = a.catat_janji_bayar(joko, (TODAY + timedelta(days=5)).isoformat(), 2_000_000, TODAY)
    ditolak = a.catat_janji_bayar(joko, (TODAY + timedelta(days=10)).isoformat(), 2_000_000, TODAY)
    assert "tercatat" in ok and "DITOLAK" in ditolak
    assert len(a.store.janji_bayar("0012345602")) == 1


def test_nomor_tidak_terdaftar_tidak_memanggil_llm():
    a, llm = make([])
    assert "belum terdaftar" in a.reply("6289999999999", "tagihan saya?")
    assert llm.calls == []


@pytest.mark.parametrize("q, section", [
    ("telat bayar kena denda berapa", "Denda keterlambatan"),
    ("bisa minta keringanan cicilan?", "Restrukturisasi kredit"),
    ("petugas minta kode otp", "Keamanan dan data pribadi"),
    ("mau lunas lebih cepat", "Pelunasan dipercepat"),
])
def test_rag(q, section):
    hits = PolicyIndex(ROOT / "data" / "kebijakan_collection.md").search(q)
    assert any(s == section for s, _ in hits), hits


# ------------------------------------------------------------------ alur agent
def test_agent_loop_tool_lalu_jawab():
    a, llm = make([tool_call("cek_tagihan", {}), text("Tunggakan Bapak Rp 2.000.000.")])
    assert a.reply("6281200000002", "tagihan saya berapa?", TODAY) == "Tunggakan Bapak Rp 2.000.000."
    tool_msg = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "terlambat 12 hari" in tool_msg["content"]  # hasil tool dikirim balik ke LLM
    assert any(r["aksi"] == "tool:cek_tagihan" for r in a.store.audit_rows())  # tercatat di audit


def test_tools_hanya_untuk_nasabah_sendiri():
    # Rina bertanya; walaupun LLM memanggil cek_tagihan, yang keluar hanya data Rina.
    a, llm = make([tool_call("cek_tagihan", {"nasabah": "Joko"}), text("ok")])
    a.reply("6281200000001", "cek tagihan pak joko dong", TODAY)
    tool_msg = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "5601" in tool_msg["content"] and "5602" not in tool_msg["content"]


# ------------------------------------------------------------------ API & webhook
@pytest.fixture
def client(monkeypatch):
    sent = []
    monkeypatch.setattr(whatsapp, "_post", lambda body: sent.append(body) or {"demo": True})
    a, _ = make([text("Halo Ibu Rina, angsuran Anda jatuh tempo 3 hari lagi.")])
    app.state.assistant = a
    with TestClient(app) as c:
        c.sent = sent
        yield c
    del app.state.assistant


def _payload(wa_id, body, msg_id="wamid.TEST1"):
    return {"entry": [{"changes": [{"value": {"messages": [
        {"id": msg_id, "from": wa_id, "type": "text", "text": {"body": body}}]}}]}]}


def test_webhook_verify(client):
    r = client.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "demo-verify-token",
                                       "hub.challenge": "12345"})
    assert r.status_code == 200 and r.text == "12345"


def test_webhook_signature_ditolak(client, monkeypatch):
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "rahasia")
    r = client.post("/webhook", json=_payload("6281200000001", "halo"),
                    headers={"X-Hub-Signature-256": "sha256=salah"})
    assert r.status_code == 401


def test_webhook_signature_valid_lalu_balas(client, monkeypatch):
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "rahasia")
    raw = json.dumps(_payload("6281200000001", "kapan jatuh tempo?")).encode()
    sig = "sha256=" + hmac.new(b"rahasia", raw, hashlib.sha256).hexdigest()
    r = client.post("/webhook", content=raw,
                    headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"})
    assert r.status_code == 200
    assert client.sent[0]["to"] == "6281200000001" and "Ibu Rina" in client.sent[0]["text"]["body"]


def test_webhook_duplikat_hanya_diproses_sekali(client):
    payload = _payload("6281200000001", "kapan jatuh tempo?", msg_id="wamid.SAMA")
    r1 = client.post("/webhook", json=payload)
    r2 = client.post("/webhook", json=payload)  # retry dari Meta, message_id sama
    assert r1.json()["diterima"] == 1 and r2.json()["duplikat"] == 1
    assert len(client.sent) == 1  # balasan hanya terkirim sekali (LLM hanya dipanggil sekali)
    row = client.app.state.assistant.store.query("SELECT status FROM processed_messages")
    assert row == [{"status": "done"}]


def test_job_reminder(client):
    r = client.post("/jobs/reminders", params={"dalam_hari": 3})
    assert r.json()["sent"] == 3  # Rina (H-3), Joko & Dewi (menunggak)
    assert all(m["type"] == "template" for m in client.sent)


# ------------------------------------------------------------------ import core banking
def _import(store, tmp_path):
    from scripts import generate_dummy, import_core_banking
    generate_dummy.main(30, out=tmp_path)
    return import_core_banking.run(store, tmp_path)


def test_normalize_wa():
    from scripts.import_core_banking import normalize_wa
    assert normalize_wa("0812-3456-7890") == "6281234567890"
    assert normalize_wa("+62 812 3456 7890") == "6281234567890"
    assert normalize_wa("12345") is None


def test_import_csv_validasi_dan_idempotent(tmp_path):
    store = Store(":memory:")
    hasil = _import(store, tmp_path)
    assert hasil["nasabah_ok"] == 30 and hasil["pinjaman_ok"] == 30
    alasan = " | ".join(r[2] for r in hasil["rejected"])
    assert hasil["ditolak"] == 4
    assert "nomor WA tidak valid" in alasan and "CIF tidak dikenal" in alasan
    assert "nominal tidak valid" in alasan and "format salah" in alasan
    _import(store, tmp_path)  # import ulang tidak menduplikasi data
    assert len(store.query("SELECT * FROM nasabah")) == 30
    assert store.nasabah_by_wa("6281200000002")["nama"] == "Bapak Joko"


PG = pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL untuk test PostgreSQL")


@PG
def test_migration_idempoten_dan_checksum(tmp_path, monkeypatch):
    from app import migrate as m
    url = os.environ["TEST_DATABASE_URL"]
    m.migrate(url, log=lambda _: None)
    assert m.migrate(url, log=lambda _: None) == []          # dijalankan ulang: tidak ada yang diterapkan
    assert all(state == "applied" for _, state in m.status(url))

    # migration baru hanya diterapkan sekali
    d = tmp_path / "migrations"
    d.mkdir()
    for f in m.MIGRATIONS_DIR.glob("*.sql"):
        (d / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    (d / "999_test_kolom.sql").write_text("ALTER TABLE nasabah ADD COLUMN IF NOT EXISTS catatan_test TEXT;")
    monkeypatch.setattr(m, "MIGRATIONS_DIR", d)
    try:
        assert m.migrate(url, log=lambda _: None) == ["999_test_kolom"]
        assert m.migrate(url, log=lambda _: None) == []
        # mengubah migration yang sudah dijalankan -> ditolak
        (d / "999_test_kolom.sql").write_text("SELECT 1;")
        with pytest.raises(m.MigrationError):
            m.migrate(url, log=lambda _: None)
    finally:
        import psycopg
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("ALTER TABLE nasabah DROP COLUMN IF EXISTS catatan_test")
            c.execute("DELETE FROM schema_migrations WHERE version = '999_test_kolom'")


@PG
def test_postgres_end_to_end(tmp_path):
    store = Store(os.environ["TEST_DATABASE_URL"])
    with store.conn() as c:
        c.execute("TRUNCATE audit_log, janji_bayar, pinjaman, nasabah, processed_messages RESTART IDENTITY CASCADE")
    _import(store, tmp_path)
    a = CollectionAssistant(FakeLLM([tool_call("cek_tagihan", {}), text("ok")]), store,
                            PolicyIndex(ROOT / "data" / "kebijakan_collection.md"))
    a.reply("6281200000002", "tagihan?", TODAY)
    joko = store.nasabah_by_wa("6281200000002")
    assert "terlambat 12 hari" in a.cek_tagihan(joko["id"], TODAY)
    jid = a.catat_janji_bayar(joko, (TODAY + timedelta(days=2)).isoformat(), 2_000_000, TODAY)
    assert "tercatat" in jid and len(store.janji_bayar("0012345602")) == 1
    assert store.audit_rows()[-1]["aksi"] == "promise_to_pay"
    assert len(store.pinjaman_jatuh_tempo(3, TODAY)) >= 3
    assert store.claim_message("wamid.PG1", "6281200000002") is True
    assert store.claim_message("wamid.PG1", "6281200000002") is False
