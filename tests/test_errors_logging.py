"""Test penanganan error (database, JSON, LLM, channel WhatsApp) dan logging aktivitas."""
import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app import jsonio, waha, whatsapp
from app.errors import DatabaseError, ExternalServiceError, JsonDataError
from app.logging_setup import JsonFormatter, mask_id
from app.main import app, handle_message
from app.store import Store
from tests.test_app import TODAY, _payload, make, text


# ------------------------------------------------------------------ JSON
def test_json_rusak_memberi_posisi_baris_kolom():
    with pytest.raises(JsonDataError) as e:
        jsonio.loads('{"a": 1,\n "b": }', source="uji")
    assert "baris 2" in str(e.value) and e.value.context["line"] == 2


def test_json_tipe_root_dan_kosong():
    with pytest.raises(JsonDataError, match="harus object"):
        jsonio.loads("[1, 2]", source="uji", expect=dict)
    with pytest.raises(JsonDataError, match="kosong"):
        jsonio.loads(b"  ", source="uji")
    assert jsonio.loads(b"", expect=dict, allow_empty=True) == {}


def test_json_file_tidak_ada_dan_tulis_atomik(tmp_path):
    with pytest.raises(JsonDataError, match="tidak ditemukan"):
        jsonio.load_file(tmp_path / "tidak_ada.json")
    target = tmp_path / "sub" / "hasil.json"
    jsonio.write_file(target, {"tanggal": TODAY, "nama": "Ibu Rina"})  # date -> string, tidak TypeError
    assert jsonio.load_file(target, expect=dict) == {"tanggal": TODAY.isoformat(), "nama": "Ibu Rina"}
    assert [p.name for p in target.parent.iterdir()] == ["hasil.json"]  # tidak ada sisa file .tmp


def test_json_file_rusak(tmp_path):
    f = tmp_path / "cases.json"
    f.write_text("[{\"q\": 1},]", encoding="utf-8")
    with pytest.raises(JsonDataError, match="JSON rusak"):
        jsonio.load_file(f, expect=list)


# ------------------------------------------------------------------ database
def test_error_database_dibungkus_dan_dirollback():
    store = Store(":memory:")
    store.seed_demo(TODAY)
    with pytest.raises(DatabaseError) as e:
        store.upsert_nasabah("CIF0009", "Duplikat", "6281200000001")  # wa_id sudah dipakai CIF0001
    assert "IntegrityError" in str(e.value)
    with pytest.raises(DatabaseError):
        store.query("SELECT * FROM tabel_tidak_ada")
    # koneksi :memory: dipakai bersama: transaksi gagal tidak boleh tertinggal / mengunci query berikutnya
    assert len(store.query("SELECT * FROM nasabah")) == 3


def test_audit_gagal_tidak_menggagalkan_alur_dan_dicatat_di_log(caplog, monkeypatch):
    store = Store(":memory:")

    def rusak(*a, **kw):
        raise DatabaseError("OperationalError: database is locked")

    monkeypatch.setattr(store, "execute", rusak)
    with caplog.at_level(logging.ERROR, logger="store"):
        store.audit("6281200000002", "promise_to_pay", {"jumlah": 1})  # tidak melempar exception
    assert "AUDIT_FALLBACK" in caplog.text
    assert caplog.records[-1].ctx["aksi"] == "promise_to_pay"


def test_audit_dicatat_di_activity_log(caplog):
    store = Store(":memory:")
    with caplog.at_level(logging.INFO, logger="activity"):
        store.audit("6281200000002", "tool:cek_tagihan", {})
    rec = [r for r in caplog.records if r.name == "activity"][-1]
    assert rec.event == "audit:tool:cek_tagihan" and rec.ctx["aktor"] == "***0002"  # nomor disamarkan


# ------------------------------------------------------------------ HTTP: request id, JSON body, health
@pytest.fixture
def api(monkeypatch):
    sent = []
    monkeypatch.setattr(whatsapp, "_post", lambda body: sent.append(body) or {"demo": True})
    a, _ = make([text("Halo")])
    app.state.assistant = a
    with TestClient(app) as c:
        c.sent, c.assistant = sent, a
        yield c
    del app.state.assistant


def test_webhook_json_rusak_400_dengan_request_id(api):
    r = api.post("/webhook", content=b'{"entry": [', headers={"X-Request-ID": "req-uji-1"})
    assert r.status_code == 400
    body = r.json()
    assert body["error"] == "invalid_json" and body["request_id"] == "req-uji-1"
    assert r.headers["X-Request-ID"] == "req-uji-1"


def test_waha_json_rusak_400(api):
    r = api.post("/waha/webhook", content=b"bukan json")
    assert r.status_code == 400 and r.json()["error"] == "invalid_json"


def test_webhook_struktur_aneh_tidak_500(api):
    r = api.post("/webhook", json={"entry": [{"changes": [{"value": {"messages": [{"type": "text"}]}}]}, "x"]})
    assert r.status_code == 200 and r.json()["diterima"] == 0


def test_database_mati_503_tanpa_bocor_detail(api, monkeypatch):
    def mati(*a, **kw):
        raise DatabaseError("OperationalError: connection refused ke 10.0.0.5")

    monkeypatch.setattr(api.assistant.store, "claim_message", mati)
    r = api.post("/webhook", json=_payload("6281200000001", "halo"))
    assert r.status_code == 503  # Meta akan mengirim ulang nanti
    assert r.json()["error"] == "database_error" and "10.0.0.5" not in r.text


def test_health_cek_database(api, monkeypatch):
    assert api.get("/health").json() == {"ok": True, "db": "ok"}
    monkeypatch.setattr(api.assistant.store, "ping", lambda: False)
    assert api.get("/health").status_code == 503


def test_error_tak_terduga_500_json(api, monkeypatch):
    monkeypatch.setattr(api.assistant.retriever, "search", lambda q, k=3: 1 / 0)
    r = api.get("/rag/search", params={"q": "denda"})
    assert r.status_code == 500 and r.json()["error"] == "internal_error" and r.json()["request_id"]


# ------------------------------------------------------------------ LLM & channel kirim
class _LLMMati:
    def __init__(self):
        self.chat = type("C", (), {"completions": type("X", (), {"create": staticmethod(self._create)})()})()

    @staticmethod
    def _create(**kw):
        raise TimeoutError("read timeout")


def test_llm_gagal_jadi_external_service_error_dan_nasabah_diberi_pesan_maaf():
    a, _ = make([])
    a.client = _LLMMati()
    with pytest.raises(ExternalServiceError, match="llm"):
        a.reply("6281200000002", "tagihan saya?")
    a.store.claim_message("m-llm", "6281200000002")
    terkirim = []
    handle_message(a, "m-llm", "6281200000002", "tagihan?", send=lambda to, t: terkirim.append(t))
    assert terkirim and "gangguan" in terkirim[0]
    assert a.store.query("SELECT status FROM processed_messages WHERE message_id = 'm-llm'") == [{"status": "failed"}]


def test_kirim_gagal_tidak_mencoba_pesan_maaf_lagi():
    a, _ = make([text("halo")])
    a.store.claim_message("m-kirim", "6281200000001")
    calls = []

    def send(to, t):
        calls.append(t)
        raise ExternalServiceError("waha", "HTTP 401")

    handle_message(a, "m-kirim", "6281200000001", "halo", send=send)
    assert len(calls) == 1  # channel rusak: pesan maaf pasti gagal juga, tidak dikirim


def test_argumen_tool_bukan_object_ditolak():
    a, _ = make([])
    joko = a.store.nasabah_by_wa("6281200000002")
    assert a._run_tool(joko, "cek_tagihan", "[1,2]", TODAY).startswith("ERROR")
    assert a.catat_janji_bayar(joko, TODAY.isoformat(), "abc", TODAY).startswith("ERROR")
    assert a.catat_janji_bayar(joko, None, 1000, TODAY).startswith("ERROR")


def test_waha_http_error_jadi_external_service_error(monkeypatch):
    monkeypatch.setenv("WAHA_URL", "http://waha.local")

    def post(url, **kw):
        return httpx.Response(401, text="unauthorized", request=httpx.Request("POST", url))

    monkeypatch.setattr(waha.httpx, "post", post)
    with pytest.raises(ExternalServiceError) as e:
        waha.send_text("6281200000001@c.us", "halo")
    assert e.value.context["status"] == 401


def test_reminder_satu_gagal_yang_lain_tetap_terkirim(api, monkeypatch):
    sent = []

    def kirim(to, template, params, lang="id"):
        if to == "6281200000002":
            raise ExternalServiceError("whatsapp", "HTTP 400")
        sent.append(to)

    monkeypatch.setattr(whatsapp, "send_template", kirim)
    r = api.post("/jobs/reminders", params={"dalam_hari": 3}).json()
    assert r["sent"] == 2 and r["failed"] == 1 and r["errors"] == [{"to": "0002", "error": "ExternalServiceError"}]
    aksi = [x["aksi"] for x in api.assistant.store.audit_rows()]
    assert aksi.count("reminder_sent") == 2 and aksi.count("reminder_failed") == 1


# ------------------------------------------------------------------ import CSV
def test_import_kolom_hilang_dan_file_hilang(tmp_path):
    from scripts import import_core_banking as imp
    store = Store(":memory:")
    with pytest.raises(imp.ImportFileError, match="tidak bisa membuka"):
        imp.run(store, tmp_path)
    (tmp_path / "nasabah.csv").write_text("cif,nama\nCIF1,Ani\n", encoding="utf-8")
    with pytest.raises(imp.ImportFileError, match="no_hp"):
        imp.run(store, tmp_path)


def test_import_baris_bentrok_ditolak_bukan_crash(tmp_path):
    from scripts import import_core_banking as imp
    store = Store(":memory:")
    (tmp_path / "nasabah.csv").write_text(
        "cif,nama,no_hp\nCIF1,Ani,081200000001\nCIF2,Budi,081200000001\n", encoding="utf-8")  # nomor sama
    (tmp_path / "pinjaman.csv").write_text(
        "no_rekening,cif,angsuran,jatuh_tempo,tunggakan,sisa_pokok\n", encoding="utf-8")
    r = imp.run(store, tmp_path)
    assert r["nasabah_ok"] == 1 and r["ditolak"] == 1 and "gagal disimpan" in r["rejected"][0][2]


# ------------------------------------------------------------------ format log
def test_format_log_json_dan_mask():
    assert mask_id("6281234567890") == "***7890"
    assert mask_id("6281234567890@c.us") == "***7890@c.us" and mask_id("") == ""
    rec = logging.LogRecord("activity", logging.INFO, __file__, 1, "tool_call", None, None)
    rec.request_id, rec.event, rec.ctx = "abc", "tool_call", {"tool": "cek_tagihan", "ms": 12}
    out = json.loads(JsonFormatter().format(rec))
    assert out["request_id"] == "abc" and out["event"] == "tool_call" and out["ctx"]["ms"] == 12


# ------------------------------------------------------------------ tabel error_log
from app import error_sink  # noqa: E402


def test_error_log_disalin_ke_tabel_dengan_request_id_dan_stack_trace(api, monkeypatch):
    monkeypatch.setattr(api.assistant.retriever, "search", lambda q, k=3: 1 / 0)
    api.get("/rag/search", params={"q": "denda"}, headers={"X-Request-ID": "uji-errlog"})
    assert error_sink.flush()
    rows = api.assistant.store.error_logs(request_id="uji-errlog")
    bug = [r for r in rows if r["error_type"] == "ZeroDivisionError"]
    assert bug and "Traceback" in bug[0]["stack_trace"] and bug[0]["logger"] == "app"
    assert any(r["logger"] == "app.access" and r["context"]["status"] == 500 for r in rows)


def test_warning_tidak_masuk_error_log(api):
    api.post("/webhook", content=b"{rusak", headers={"X-Request-ID": "uji-warn"})
    error_sink.flush()
    assert api.assistant.store.error_logs(request_id="uji-warn") == []


def test_error_log_gagal_tulis_tidak_rekursif_dan_tidak_memblokir(capsys, monkeypatch):
    # Tiru mesin yang baru boot (runner CI): monotonic() masih kecil. Dulu peringatan pertama jadi hilang.
    monkeypatch.setattr(error_sink.time, "monotonic", lambda: 5.0)
    store = Store(":memory:")
    error_sink.install(store)
    try:
        def rusak(row):
            raise DatabaseError("database mati")

        store.insert_error_log = rusak
        for _ in range(3):
            logging.getLogger("uji").error("error saat database mati")
        assert error_sink.flush()
        assert error_sink.stats()["failed"] == 3
        assert capsys.readouterr().err.count("[error_sink]") == 1  # peringatan stderr dibatasi, tanpa rekursi
    finally:
        error_sink.uninstall()


def test_purge_error_log():
    store = Store(":memory:")
    store.insert_error_log({"level": "ERROR", "logger": "uji", "message": "lama"})
    store.execute("UPDATE error_log SET waktu = datetime('now', '-100 days')")
    store.insert_error_log({"level": "ERROR", "logger": "uji", "message": "baru", "context": {"a": 1}})
    assert store.purge_error_log(90) == 1
    assert [(r["message"], r["context"]) for r in store.error_logs()] == [("baru", {"a": 1})]
