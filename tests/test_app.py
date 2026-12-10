"""Test tanpa API key: LLM diganti klien palsu yang membalas sesuai skrip."""
import hashlib
import os
import re
import hmac
import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from app import waha, whatsapp
from app.assistant import CollectionAssistant
from app.main import app
from app.rag import HybridRetriever, PgRetriever, has_pgvector, ingest, load_chunks, rrf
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
    return CollectionAssistant(llm, store, HybridRetriever.from_folder()), llm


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
    hits = HybridRetriever.from_folder().search(q)
    assert any(h.chunk.section == section for h in hits), [h.chunk.section for h in hits]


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


# ------------------------------------------------------------------ WAHA (uji internal)
@pytest.fixture
def waha_client(client, monkeypatch):
    sent = []
    monkeypatch.setattr(waha, "send_text", lambda chat_id, t: sent.append((chat_id, t)) or {"demo": True})
    client.waha_sent = sent
    return client


def _waha_event(chat_id, body, msg_id="false_6281200000001@c.us_ABC", from_me=False):
    return {"id": "evt_1", "event": "message", "session": "default",
            "payload": {"id": msg_id, "from": chat_id, "fromMe": from_me, "body": body, "hasMedia": False}}


def test_waha_hmac_ditolak(waha_client, monkeypatch):
    monkeypatch.setenv("WAHA_WEBHOOK_SECRET", "rahasia")
    r = waha_client.post("/waha/webhook", json=_waha_event("6281200000001@c.us", "halo"),
                         headers={"X-Webhook-Hmac": "salah"})
    assert r.status_code == 401


def test_waha_hmac_valid_lalu_balas_dan_dedup(waha_client, monkeypatch):
    monkeypatch.setenv("WAHA_WEBHOOK_SECRET", "rahasia")
    raw = json.dumps(_waha_event("6281200000001@c.us", "kapan jatuh tempo?")).encode()
    sig = hmac.new(b"rahasia", raw, hashlib.sha512).hexdigest()
    headers = {"X-Webhook-Hmac": sig, "Content-Type": "application/json"}
    r1 = waha_client.post("/waha/webhook", content=raw, headers=headers)
    r2 = waha_client.post("/waha/webhook", content=raw, headers=headers)  # retry WAHA
    assert r1.json()["diterima"] == 1 and r2.json()["duplikat"] == 1
    assert waha_client.waha_sent == [("6281200000001@c.us", "Halo Ibu Rina, angsuran Anda jatuh tempo 3 hari lagi.")]
    assert waha_client.sent == []  # tidak lewat Cloud API


def test_kirim_gagal_tidak_melempar_exception():
    from app.main import handle_message
    a, _ = make([text("halo")])
    a.store.claim_message("m-gagal", "6281200000001")

    def send_rusak(to, t):
        raise RuntimeError("401 Unauthorized")

    handle_message(a, "m-gagal", "6281200000001", "halo", send=send_rusak, to="6281200000001@c.us")
    assert a.store.query("SELECT status FROM processed_messages WHERE message_id = 'm-gagal'") == [{"status": "failed"}]


def test_waha_abaikan_grup_fromme_dan_status():
    assert waha.parse_incoming(_waha_event("1203630@g.us", "halo")) == []
    assert waha.parse_incoming(_waha_event("6281200000001@c.us", "halo", from_me=True)) == []
    assert waha.parse_incoming({"event": "message.ack", "payload": {}}) == []
    assert waha.resolve_wa_id("6281200000001@c.us") == "6281200000001"
    assert waha.resolve_wa_id("6281200000001:12@s.whatsapp.net") == "6281200000001"


def test_waha_lid_tidak_terjemah_dicatat(waha_client, monkeypatch):
    monkeypatch.setattr(waha, "resolve_wa_id", lambda chat_id: None)
    r = waha_client.post("/waha/webhook", json=_waha_event("111111111111111@lid", "halo"))
    assert r.json()["diterima"] == 0 and waha_client.waha_sent == []
    aksi = [row["aksi"] for row in waha_client.app.state.assistant.store.audit_rows()]
    assert "waha_unresolved_sender" in aksi


# ------------------------------------------------------------------ mode tamu (nomor tidak terdaftar)
def test_tamu_bisa_tanya_kebijakan_lewat_rag(monkeypatch):
    monkeypatch.setenv("GUEST_MODE", "on")
    a, llm = make([tool_call("cari_kebijakan", {"pertanyaan": "jam buka kantor hari sabtu"}),
                   text("Sabtu buka 08.00–12.00. (Sumber: FAQ Layanan Nasabah Kredit › Jam operasional kantor)")])
    out = a.reply("6289999999999", "kantor buka hari sabtu?", TODAY)
    assert "Sumber" in out
    assert [t["function"]["name"] for t in llm.calls[0]["tools"]] == ["cari_kebijakan"]  # hanya RAG
    assert "BUKAN nasabah terdaftar" in llm.calls[0]["messages"][0]["content"]
    tool_msg = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "Jam operasional kantor" in tool_msg["content"]
    aksi = [r["aksi"] for r in a.store.audit_rows()]
    assert "guest_message" in aksi and "rag_retrieval" in aksi


def test_tamu_tidak_bisa_akses_tagihan_walau_llm_memanggil(monkeypatch):
    monkeypatch.setenv("GUEST_MODE", "on")
    a, llm = make([tool_call("cek_tagihan", {}), text("Maaf, layanan itu khusus nasabah terdaftar.")])
    a.reply("6289999999999", "tagihan pak joko berapa?", TODAY)
    tool_msg = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"][0]
    assert tool_msg["content"].startswith("DITOLAK") and "Rp" not in tool_msg["content"]
    assert a.store.janji_bayar("0012345602") == []


def test_tamu_dibatasi_per_hari(monkeypatch):
    monkeypatch.setenv("GUEST_MODE", "on")
    monkeypatch.setenv("GUEST_DAILY_LIMIT", "2")
    a, llm = make([text("jawaban 1"), text("jawaban 2")])
    assert a.reply("6289999999999", "halo", TODAY) == "jawaban 1"
    assert a.reply("6289999999999", "halo lagi", TODAY) == "jawaban 2"
    assert "batas pertanyaan" in a.reply("6289999999999", "halo ketiga", TODAY)
    assert len(llm.calls) == 2  # pesan ke-3 tidak memanggil LLM
    assert a.store.count_audit_since("6289999999999", "guest_message") == 2


def test_sumber_palsu_dihapus_sumber_asli_dipertahankan(monkeypatch):
    from app.assistant import strip_unverified_sources
    asli = "Kebijakan Penagihan & Layanan Nasabah › Janji bayar (promise to pay)"
    out, removed = strip_unverified_sources(f"Bisa. (Sumber: {asli}) (Sumber: FAQ › Karangan)", {asli})
    assert out == f"Bisa. (Sumber: {asli})" and removed == ["FAQ › Karangan"]

    monkeypatch.setenv("GUEST_MODE", "on")  # LLM menulis sumber tanpa memanggil RAG -> dihapus + diaudit
    a, _ = make([text("Hanya untuk nasabah terdaftar. (Sumber: FAQ Layanan Nasabah Kredit › Layanan terkait tagihan)")])
    assert a.reply("6289999999999", "cek tagihan saya", TODAY) == "Hanya untuk nasabah terdaftar."
    assert any(r["aksi"] == "citation_removed" for r in a.store.audit_rows())


def test_tamu_mati_secara_default():
    a, llm = make([])
    assert "belum terdaftar" in a.reply("6289999999999", "jam buka kantor?", TODAY)
    assert llm.calls == []


def test_waha_lid_dilayani_sebagai_tamu(waha_client, monkeypatch):
    monkeypatch.setenv("GUEST_MODE", "on")
    monkeypatch.setattr(waha, "resolve_wa_id", lambda chat_id: None)
    r = waha_client.post("/waha/webhook", json=_waha_event("111111111111111@lid", "halo", msg_id="m-lid"))
    assert r.json()["diterima"] == 1
    assert waha_client.waha_sent and waha_client.waha_sent[0][0] == "111111111111111@lid"
    aksi = [row["aksi"] for row in waha_client.app.state.assistant.store.audit_rows()]
    assert "guest_message" in aksi


def test_add_tester_pakai_nomor_penguji():
    from scripts import add_tester
    store = Store(":memory:")
    store.seed_demo(TODAY)
    r = add_tester.run(store, "0812-3456-7890", "CIF0002")
    assert r == {"cif": "CIF0002", "nama": "Bapak Joko", "wa_id": "6281234567890"}
    assert store.nasabah_by_wa("6281234567890")["cif"] == "CIF0002"
    add_tester.run(store, "6281234567890", "CIF0001")  # pindah: nomor dilepas dari CIF0002
    assert store.nasabah_by_wa("6281234567890")["cif"] == "CIF0001"
    with pytest.raises(ValueError):
        add_tester.run(store, "12345")


def test_remove_tester_nomor_jadi_tamu():
    from scripts import add_tester, remove_tester
    store = Store(":memory:")
    store.seed_demo(TODAY)
    add_tester.run(store, "6281234567890", "CIF0002")
    r = remove_tester.run(store, "0812-3456-7890")
    assert r == {"cif": "CIF0002", "nama": "Bapak Joko", "wa_id": "6281234567890"}
    assert store.nasabah_by_wa("6281234567890") is None  # sekarang tamu
    assert store.query("SELECT 1 FROM nasabah WHERE cif = 'CIF0002'")  # nasabahnya tetap ada
    with pytest.raises(ValueError):
        remove_tester.run(store, "6281234567890")  # sudah tamu
    with pytest.raises(ValueError):
        remove_tester.run(store, "12345")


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
        c.execute("TRUNCATE audit_log, janji_bayar, pinjaman, nasabah, processed_messages, doc_chunks "
                  "RESTART IDENTITY CASCADE")
    _import(store, tmp_path)
    a = CollectionAssistant(FakeLLM([tool_call("cek_tagihan", {}), text("ok")]), store,
                            HybridRetriever.from_folder())
    a.reply("6281200000002", "tagihan?", TODAY)
    joko = store.nasabah_by_wa("6281200000002")
    assert "terlambat 12 hari" in a.cek_tagihan(joko["id"], TODAY)
    jid = a.catat_janji_bayar(joko, (TODAY + timedelta(days=2)).isoformat(), 2_000_000, TODAY)
    assert "tercatat" in jid and len(store.janji_bayar("0012345602")) == 1
    assert store.audit_rows()[-1]["aksi"] == "promise_to_pay"
    assert len(store.pinjaman_jatuh_tempo(3, TODAY)) >= 3
    assert store.claim_message("wamid.PG1", "6281200000002") is True
    assert store.claim_message("wamid.PG1", "6281200000002") is False



# ------------------------------------------------------------------ RAG
class FakeEmbedder:
    """Embedding palsu berbasis 'konsep' agar test vector search tidak perlu download model."""
    model = "fake-concepts-v1"
    CONCEPTS = {"late": ["denda", "telat", "terlambat", "keterlambatan", "nunggak"],
                "death": ["meninggal", "wafat", "asuransi", "ahli", "waris"],
                "office": ["kantor", "buka", "operasional", "sabtu", "jam"]}

    def embed(self, texts):
        out = []
        for t in texts:
            words = re.findall(r"[a-z]+", t.lower())
            vec = [float(sum(words.count(k) for k in kws)) for kws in self.CONCEPTS.values()]
            out.append(vec + [0.0] * (384 - len(vec)))  # 384 dimensi = kolom pgvector (cosine tidak berubah)
        return out


def test_chunking_dan_citation():
    chunks = load_chunks()
    assert len({c.id for c in chunks}) == len(chunks)  # id unik
    assert {c.source for c in chunks} == {"kebijakan_penagihan", "faq_layanan_nasabah", "sop_penagihan_lapangan"}
    denda = next(c for c in chunks if c.section == "Denda keterlambatan")
    assert denda.citation == "Kebijakan Penagihan & Layanan Nasabah › Denda keterlambatan"


def test_rrf_menggabungkan_dua_ranking():
    merged = [cid for cid, _ in rrf([["a", "b", "c"], ["c", "a"]])]
    assert merged[0] == "a" and set(merged) == {"a", "b", "c"}


def test_rag_tidak_mengarang_jika_tidak_relevan():
    assert HybridRetriever.from_folder().search("resep nasi goreng spesial") == []


def test_rag_hybrid_vector_menemukan_tanpa_kata_yang_sama():
    # "wafat" tidak ada di dokumen -> BM25 tidak menemukan, vector search (konsep) menemukan Asuransi kredit
    r = HybridRetriever(load_chunks(), FakeEmbedder())
    assert r.keyword_ranking("kalau wafat bagaimana") == []
    hits = r.search("kalau wafat bagaimana")
    assert hits and hits[0].chunk.section == "Asuransi kredit" and "vector" in hits[0].signals


def test_tool_cari_kebijakan_memberi_sumber_dan_audit():
    a, _ = make([])
    out = a.cari_kebijakan("6281200000002", "telat bayar kena denda berapa")
    assert "(Sumber: Kebijakan Penagihan & Layanan Nasabah › Denda keterlambatan)" in out
    log = [r for r in a.store.audit_rows() if r["aksi"] == "rag_retrieval"][-1]
    assert "kebijakan_penagihan#denda-keterlambatan-1" in log["detail"]
    assert a.cari_kebijakan("6281200000002", "resep nasi goreng") == "TIDAK DITEMUKAN di dokumen resmi BPR."


def test_retrieval_eval_minimal():
    from eval.eval_retrieval import evaluate
    cases = json.loads((ROOT / "eval" / "retrieval_cases.json").read_text(encoding="utf-8"))
    m = evaluate(HybridRetriever.from_folder(), cases)
    assert m["hit@3"] >= 0.9 and m["mrr"] >= 0.8, m  # gagal jika perubahan dokumen/prompt merusak retrieval


def test_endpoint_rag_search(client):
    r = client.get("/rag/search", params={"q": "jam buka kantor hari sabtu"})
    assert r.status_code == 200
    assert r.json()["hits"][0]["citation"].endswith("Jam operasional kantor")


@PG
def test_postgres_ingest_idempoten_dan_retrieval(tmp_path):
    from app.store import Store
    store = Store(os.environ["TEST_DATABASE_URL"])
    with store.conn() as c:
        c.execute("TRUNCATE doc_chunks")
    docs = tmp_path / "docs"
    docs.mkdir()
    for f in (ROOT / "data" / "docs").glob("*.md"):
        (docs / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")

    first = ingest(store, docs, FakeEmbedder())
    assert first["upserted"] == first["total"] == first["embedded"] and first["deleted"] == 0
    again = ingest(store, docs, FakeEmbedder())
    assert again["upserted"] == 0 and again["unchanged"] == first["total"]  # tidak embed ulang

    faq = docs / "faq_layanan_nasabah.md"
    faq.write_text(faq.read_text(encoding="utf-8").replace("08.00–15.00", "08.00–16.00"), encoding="utf-8")
    changed = ingest(store, docs, FakeEmbedder())
    assert changed["upserted"] == 1  # hanya chunk yang berubah
    (docs / "sop_penagihan_lapangan.md").unlink()
    removed = ingest(store, docs, FakeEmbedder())
    assert removed["deleted"] > 0

    kw = PgRetriever(store)  # keyword: full-text search PostgreSQL
    assert kw.search("kantor buka hari sabtu")[0].chunk.section == "Jam operasional kantor"
    assert "08.00–16.00" in kw.search("kantor buka hari sabtu")[0].chunk.text  # isi terbaru ter-index
    assert kw.search("resep nasi goreng") == []
    hybrid = PgRetriever(store, FakeEmbedder())  # + vector dari embedding yang tersimpan di doc_chunks
    assert hybrid.search("kalau wafat bagaimana")[0].chunk.section == "Asuransi kredit"


# ------------------------------------------------------------------ pgvector
@pytest.fixture
def pgvector_store():
    """Store PostgreSQL dengan pgvector aktif; test di-skip kalau extension vector tidak tersedia."""
    import psycopg
    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url) as c:
        if not c.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone():
            pytest.skip("extension vector tidak tersedia di database test (pakai image pgvector/pgvector:pg16)")
    store = Store(url)
    if not has_pgvector(store):
        pytest.skip("kolom doc_chunks.embedding_vec belum ada (004_pgvector tercatat saat extension belum ada)")
    with store.conn() as c:
        c.execute("TRUNCATE doc_chunks")
    return store


@PG
def test_pgvector_ingest_hnsw_dan_vector_search(pgvector_store):
    store = pgvector_store
    r = ingest(store, ROOT / "data" / "docs", FakeEmbedder())
    assert r["embedded"] == r["total"] and r["vector_store"] == "pgvector"

    row = store.query("SELECT count(*) AS n, count(embedding_vec) AS v, max(vector_dims(embedding_vec)) AS dim "
                      "FROM doc_chunks")[0]
    assert row["n"] == row["v"] == r["total"] and row["dim"] == 384

    idx = store.query("SELECT indexdef FROM pg_indexes WHERE tablename = 'doc_chunks' "
                      "AND indexname = 'idx_doc_chunks_embedding_hnsw'")
    assert idx and "hnsw" in idx[0]["indexdef"] and "vector_cosine_ops" in idx[0]["indexdef"]

    retriever = PgRetriever(store, FakeEmbedder())
    assert retriever.vector_backend == "pgvector" and retriever.vectors is None  # vektor tidak dimuat ke Python
    assert retriever.keyword_ranking("kalau wafat bagaimana") == []  # kata "wafat" tidak ada di dokumen
    hits = retriever.search("kalau wafat bagaimana")
    assert hits[0].chunk.section == "Asuransi kredit" and hits[0].signals.get("vector") == 1
    assert retriever.vector_ranking("resep nasi goreng") == []  # di bawah min_vector_sim


@PG
def test_pgvector_ingest_isi_embedding_vec_yang_kosong(pgvector_store):
    store = pgvector_store
    total = ingest(store, ROOT / "data" / "docs", FakeEmbedder())["total"]
    assert ingest(store, ROOT / "data" / "docs", FakeEmbedder())["upserted"] == 0  # idempoten
    with store.conn() as c:  # mis. chunk lama dari sebelum migration 004
        c.execute("UPDATE doc_chunks SET embedding_vec = NULL WHERE id = 'faq_layanan_nasabah#asuransi-kredit-1'")
    again = ingest(store, ROOT / "data" / "docs", FakeEmbedder())
    assert again["upserted"] == again["embedded"] == 1 and again["unchanged"] == total - 1
    assert store.query("SELECT count(embedding_vec) AS v FROM doc_chunks")[0]["v"] == total


@PG
def test_pgvector_dimensi_salah_ditolak_dan_fallback(pgvector_store, monkeypatch):
    store = pgvector_store

    class Embedder768(FakeEmbedder):
        model = "fake-768"

        def embed(self, texts):
            return [v + [0.0] * 384 for v in super().embed(texts)]

    with pytest.raises(ValueError, match="migration baru"):
        ingest(store, ROOT / "data" / "docs", Embedder768())
    assert store.query("SELECT count(*) AS n FROM doc_chunks")[0]["n"] == 0  # tidak ada yang ditulis

    ingest(store, ROOT / "data" / "docs", FakeEmbedder())
    with pytest.raises(ValueError, match="migration baru"):
        PgRetriever(store, Embedder768())

    # database tanpa pgvector: kembali ke REAL[] + cosine di Python
    import app.rag as rag
    monkeypatch.setattr(rag, "has_pgvector", lambda store: False)
    fallback = PgRetriever(store, FakeEmbedder())
    assert fallback.vector_backend == "real[] (python)" and len(fallback.vectors) > 0
    assert fallback.search("kalau wafat bagaimana")[0].chunk.section == "Asuransi kredit"
