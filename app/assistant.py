"""Asisten collection: LLM + tool calling, tanpa framework.

Poin desain:
- Nasabah diidentifikasi dari nomor WhatsApp. Tools HANYA bisa melihat data nasabah itu
  (LLM tidak bisa diminta "cek tagihan orang lain").
- Jawaban soal kebijakan diambil dari dokumen (RAG), bukan dari ingatan model.
- Setiap aksi dicatat di audit_log. Nomor rekening disamarkan di log.
- Mode tamu (GUEST_MODE=on): nomor yang TIDAK terdaftar hanya boleh bertanya kebijakan/FAQ lewat RAG
  (tool cari_kebijakan saja, tanpa akses data nasabah), dengan batas GUEST_DAILY_LIMIT pesan per 24 jam.
"""
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta

from app.errors import AppError, ExternalServiceError
from app.logging_setup import activity, mask_id
from app.rag import HybridRetriever
from app.store import Store

log = logging.getLogger("assistant")

MAX_STEPS = 5
DENDA_PER_HARI = 0.001  # 0,1% per hari dari tunggakan

SYSTEM_PROMPT = """Kamu asisten WhatsApp resmi BPR Maju Sejahtera untuk nasabah kredit.
Nasabah yang sedang chat: {nama}. Hari ini: {today}.

Aturan:
- Bahasa Indonesia yang sopan, singkat (maks 4 kalimat), cocok untuk WhatsApp.
- Data tagihan WAJIB dari tool `cek_tagihan`. Jangan mengarang angka.
- Pertanyaan soal aturan, kebijakan, layanan, atau prosedur WAJIB dijawab dari tool `cari_kebijakan`,
  HANYA berdasarkan hasilnya, dan akhiri dengan sumbernya, mis. "(Sumber: Kebijakan Penagihan › Denda keterlambatan)".
- Tulis "(Sumber: ...)" HANYA jika jawabanmu memakai hasil `cari_kebijakan`, salin persis dari hasil tool.
  Jangan menulis sumber untuk data tagihan, penolakan, atau jawaban yang tidak berasal dari tool.
- Jika `cari_kebijakan` mengembalikan TIDAK DITEMUKAN, katakan informasinya tidak tersedia dan arahkan ke
  customer service 021-555-0123. Jangan menjawab dari pengetahuan umum.
- Janji bayar dicatat dengan `catat_janji_bayar`, maksimal 7 hari dari hari ini.
- Kamu TIDAK bisa menyetujui restrukturisasi, keringanan denda, atau pelunasan; arahkan ke kantor BPR.
- Jangan pernah meminta PIN, password, atau OTP. Jangan bahas data nasabah lain.
"""


GUEST_PROMPT = """Kamu asisten WhatsApp resmi BPR Maju Sejahtera. Hari ini: {today}.
Yang sedang chat BUKAN nasabah terdaftar (nomornya tidak terdaftar sebagai nasabah kredit).

Aturan:
- Bahasa Indonesia yang sopan, singkat (maks 4 kalimat), cocok untuk WhatsApp.
- Kamu HANYA menjawab pertanyaan umum soal aturan, kebijakan, layanan, atau prosedur BPR, WAJIB dari tool
  `cari_kebijakan`, HANYA berdasarkan hasilnya, dan akhiri dengan sumbernya, mis. "(Sumber: FAQ › Jam operasional kantor)".
- Tulis "(Sumber: ...)" HANYA jika jawabanmu memakai hasil `cari_kebijakan`, salin persis dari hasil tool.
  Jangan menulis sumber untuk penolakan atau jawaban yang tidak berasal dari tool.
- Jika `cari_kebijakan` mengembalikan TIDAK DITEMUKAN, katakan informasinya tidak tersedia dan arahkan ke
  customer service 021-555-0123. Jangan menjawab dari pengetahuan umum.
- Kamu TIDAK punya akses ke data tagihan, pinjaman, atau janji bayar siapa pun. Jika ditanya tagihan/janji bayar,
  jelaskan bahwa layanan itu hanya untuk nomor WhatsApp yang terdaftar sebagai nasabah, dan arahkan ke
  customer service 021-555-0123 untuk mendaftarkan/memperbarui nomor.
- Jangan meminta nomor rekening, NIK, PIN, password, atau OTP. Jangan bahas data nasabah lain.
- Tolak dengan sopan pertanyaan di luar layanan BPR.
"""

GUEST_LIMIT_TEXT = ("Mohon maaf, batas pertanyaan untuk nomor yang belum terdaftar sudah tercapai hari ini. "
                    "Silakan coba lagi besok atau hubungi customer service BPR di 021-555-0123.")
UNKNOWN_TEXT = ("Mohon maaf, nomor ini belum terdaftar sebagai nasabah. "
                "Silakan hubungi customer service BPR di 021-555-0123.")


SOURCE_RE = re.compile(r"\s*\(Sumber:\s*((?:[^()]|\([^()]*\))*)\)")  # boleh 1 tingkat kurung di judul


def strip_unverified_sources(answer: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Hapus '(Sumber: X)' yang X-nya tidak dikembalikan cari_kebijakan pada giliran ini (citation palsu)."""
    removed: list[str] = []

    def keep(m: re.Match) -> str:
        if m.group(1).strip() in allowed:
            return m.group(0)
        removed.append(m.group(1).strip())
        return ""

    return SOURCE_RE.sub(keep, answer).strip(), removed


def guest_mode() -> bool:
    return os.getenv("GUEST_MODE", "off").strip().lower() in ("1", "on", "true", "yes")


def guest_daily_limit() -> int:
    raw = os.getenv("GUEST_DAILY_LIMIT", "10")
    try:
        return max(int(raw), 0)
    except ValueError:
        log.warning("GUEST_DAILY_LIMIT tidak valid (%r), memakai 10", raw)
        return 10


def rupiah(n: float) -> str:
    return "Rp " + f"{round(n):,}".replace(",", ".")


def mask(no_rek: str) -> str:
    return "*" * (len(no_rek) - 4) + no_rek[-4:]


TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "cek_tagihan",
        "description": "Lihat angsuran, jatuh tempo, tunggakan, hari keterlambatan, dan denda milik nasabah ini.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "catat_janji_bayar",
        "description": "Catat janji bayar nasabah ini. tanggal format YYYY-MM-DD, maks 7 hari dari hari ini.",
        "parameters": {"type": "object", "properties": {
            "tanggal": {"type": "string"}, "jumlah": {"type": "integer"},
        }, "required": ["tanggal", "jumlah"]},
    }},
    {"type": "function", "function": {
        "name": "cari_kebijakan",
        "description": ("Cari di dokumen resmi BPR (kebijakan penagihan, FAQ layanan, SOP penagihan lapangan): "
                        "pembayaran, virtual account, denda, janji bayar, restrukturisasi, pelunasan, jaminan, "
                        "jam operasional, perubahan data, identitas petugas, surat peringatan, pengaduan, keamanan."),
        "parameters": {"type": "object", "properties": {"pertanyaan": {"type": "string"}},
                       "required": ["pertanyaan"]},
    }},
]
GUEST_TOOL_SPECS = [t for t in TOOL_SPECS if t["function"]["name"] == "cari_kebijakan"]


class CollectionAssistant:
    def __init__(self, client, store: Store, retriever: HybridRetriever, model: str | None = None):
        self.client = client  # OpenAI-compatible client (DeepSeek, OpenAI, Azure OpenAI)
        self.store = store
        self.retriever = retriever  # HybridRetriever (file) atau PgRetriever (PostgreSQL)
        self.model = model or os.getenv("LLM_MODEL", "deepseek-v4-flash")
        self.history: dict[str, list[dict]] = {}  # demo: in-memory; production: Redis/DB

    # ------------------------------------------------------------------ main loop
    def reply(self, wa_id: str, text: str, today: date | None = None) -> str:
        today = today or date.today()
        nasabah = self.store.nasabah_by_wa(wa_id)
        if not nasabah:
            return self._reply_guest(wa_id, text, today)

        activity("message_in", wa=mask_id(wa_id), role="nasabah", length=len(text))
        self.store.audit(wa_id, "message_in", {"len": len(text)})
        system = SYSTEM_PROMPT.format(nama=nasabah["nama"], today=today)
        return self._agent_loop(wa_id, text, system, TOOL_SPECS,
                                lambda name, raw: self._run_tool(nasabah, name, raw, today))

    def _reply_guest(self, wa_id: str, text: str, today: date) -> str:
        """Nomor tidak terdaftar: tolak (default) atau, bila GUEST_MODE=on, jawab FAQ/kebijakan lewat RAG saja."""
        if not guest_mode():
            activity("message_in", wa=mask_id(wa_id), role="unknown", length=len(text), handled="rejected")
            self.store.audit(wa_id, "unknown_number")
            return UNKNOWN_TEXT
        limit = guest_daily_limit()
        if self.store.count_audit_since(wa_id, "guest_message", 24) >= limit:
            activity("guest_limited", logging.WARNING, wa=mask_id(wa_id), limit=limit)
            self.store.audit(wa_id, "guest_limited", {"limit": limit})  # LLM tidak dipanggil
            return GUEST_LIMIT_TEXT
        activity("message_in", wa=mask_id(wa_id), role="guest", length=len(text))
        self.store.audit(wa_id, "guest_message", {"len": len(text)})
        return self._agent_loop(wa_id, text, GUEST_PROMPT.format(today=today), GUEST_TOOL_SPECS,
                                lambda name, raw: self._run_guest_tool(wa_id, name, raw))

    def _agent_loop(self, wa_id: str, text: str, system: str, tools: list, run_tool) -> str:
        msgs = self.history.setdefault(wa_id, [])
        msgs.append({"role": "user", "content": text})
        sources: set[str] = set()  # citation yang benar-benar dikembalikan RAG pada giliran ini
        started = time.perf_counter()
        for step in range(1, MAX_STEPS + 1):
            msg = self._call_llm(wa_id, step, system, msgs, tools)
            calls = msg.tool_calls or []
            if not calls:
                answer, removed = strip_unverified_sources((msg.content or "").strip(), sources)
                if removed:
                    log.warning("citation palsu dihapus dari jawaban", extra={"ctx": {"sources": removed}})
                    self.store.audit(wa_id, "citation_removed", {"sources": removed})
                msgs.append({"role": "assistant", "content": answer})
                activity("reply_ready", wa=mask_id(wa_id), steps=step, length=len(answer),
                         ms=round((time.perf_counter() - started) * 1000))
                return answer

            msgs.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls
            ]})
            for c in calls:
                result = self._exec_tool(wa_id, c.function.name, c.function.arguments, run_tool)
                if c.function.name == "cari_kebijakan":
                    sources.update(m.strip() for m in SOURCE_RE.findall(result))
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": result})

        log.warning("agent loop mencapai batas %d langkah tanpa jawaban akhir", MAX_STEPS,
                    extra={"ctx": {"wa": mask_id(wa_id)}})
        activity("reply_max_steps", logging.WARNING, wa=mask_id(wa_id), steps=MAX_STEPS)
        return "Mohon maaf, permintaan Anda belum bisa diproses. Silakan hubungi customer service kami."

    def _call_llm(self, wa_id: str, step: int, system: str, msgs: list, tools: list):
        """Satu panggilan LLM. Error SDK/jaringan -> ExternalServiceError; respons kosong juga dianggap gagal."""
        start = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "system", "content": system}] + msgs[-12:],
                tools=tools, temperature=0.2,
            )
            msg = resp.choices[0].message
        except (IndexError, AttributeError) as e:
            ms = round((time.perf_counter() - start) * 1000)
            log.error("respons LLM tidak memiliki choices/message", extra={"ctx": {"model": self.model, "ms": ms}})
            activity("llm_call_failed", logging.ERROR, wa=mask_id(wa_id), step=step, error="empty_response", ms=ms)
            raise ExternalServiceError("llm", "respons LLM kosong / tidak sesuai format") from e
        except Exception as e:  # openai.APIError, timeout, koneksi, auth
            ms = round((time.perf_counter() - start) * 1000)
            status = getattr(e, "status_code", None)
            log.error("panggilan LLM gagal: %s", type(e).__name__, exc_info=True,
                      extra={"ctx": {"model": self.model, "status": status, "step": step, "ms": ms}})
            activity("llm_call_failed", logging.ERROR, wa=mask_id(wa_id), step=step,
                     error=type(e).__name__, status=status, ms=ms)
            raise ExternalServiceError("llm", f"{type(e).__name__}", context={"status": status}) from e
        usage = getattr(resp, "usage", None)
        activity("llm_call", wa=mask_id(wa_id), step=step, model=self.model,
                 ms=round((time.perf_counter() - start) * 1000),
                 tool_calls=[c.function.name for c in (msg.tool_calls or [])],
                 tokens=getattr(usage, "total_tokens", None))
        return msg

    def _exec_tool(self, wa_id: str, name: str, raw_args: str, run_tool) -> str:
        """Jalankan tool dengan pencatatan durasi & hasil. Error aplikasi diteruskan (fail closed):
        LLM tidak boleh diberi hasil setengah jadi yang bisa membuatnya mengarang data tagihan."""
        start = time.perf_counter()
        try:
            result = run_tool(name, raw_args)
        except AppError:
            activity("tool_failed", logging.ERROR, wa=mask_id(wa_id), tool=name,
                     ms=round((time.perf_counter() - start) * 1000))
            raise
        except Exception as e:
            log.exception("tool %s error tak terduga", name)
            activity("tool_failed", logging.ERROR, wa=mask_id(wa_id), tool=name, error=type(e).__name__,
                     ms=round((time.perf_counter() - start) * 1000))
            raise
        outcome = "error" if result.startswith(("ERROR", "DITOLAK")) else "ok"
        activity("tool_call", wa=mask_id(wa_id), tool=name, outcome=outcome,
                 ms=round((time.perf_counter() - start) * 1000))
        return result

    # ------------------------------------------------------------------ tools
    @staticmethod
    def _parse_args(name: str, raw_args: str) -> dict | None:
        """Argumen tool dari LLM: harus object JSON. None bila rusak (dikembalikan ke LLM sebagai ERROR)."""
        try:
            args = json.loads(raw_args or "{}")
        except (json.JSONDecodeError, TypeError) as e:
            log.warning("argumen tool %s bukan JSON valid: %s", name, e)
            return None
        if not isinstance(args, dict):
            log.warning("argumen tool %s bukan object JSON (%s)", name, type(args).__name__)
            return None
        return args

    def _run_tool(self, nasabah, name: str, raw_args: str, today: date) -> str:
        args = self._parse_args(name, raw_args)
        if args is None:
            return "ERROR: argumen tidak valid"
        self.store.audit(nasabah["wa_id"], f"tool:{name}", args)

        if name == "cek_tagihan":
            return self.cek_tagihan(nasabah["id"], today)
        if name == "catat_janji_bayar":
            return self.catat_janji_bayar(nasabah, args.get("tanggal", ""), args.get("jumlah", 0), today)
        if name == "cari_kebijakan":
            return self.cari_kebijakan(nasabah["wa_id"], args.get("pertanyaan", ""))
        return f"ERROR: tool {name} tidak dikenal"

    def _run_guest_tool(self, wa_id: str, name: str, raw_args: str) -> str:
        """Tamu hanya boleh cari_kebijakan; tool lain ditolak di kode (tidak bergantung pada prompt)."""
        args = self._parse_args(name, raw_args)
        if args is None:
            return "ERROR: argumen tidak valid"
        if name != "cari_kebijakan":
            log.warning("tamu mencoba memanggil tool terlarang %s", name, extra={"ctx": {"wa": mask_id(wa_id)}})
        self.store.audit(wa_id, f"guest_tool:{name}", args if name == "cari_kebijakan" else {})
        if name == "cari_kebijakan":
            return self.cari_kebijakan(wa_id, args.get("pertanyaan", ""))
        return ("DITOLAK: nomor ini tidak terdaftar sebagai nasabah, jadi tidak ada akses ke data tagihan atau "
                "janji bayar. Arahkan ke customer service 021-555-0123.")

    def cari_kebijakan(self, wa_id: str, pertanyaan: str) -> str:
        if not isinstance(pertanyaan, str) or not pertanyaan.strip():
            return "ERROR: pertanyaan kosong"
        try:
            hits = self.retriever.search(pertanyaan, k=3)
        except AppError:
            raise
        except Exception as e:  # embedder/model error: jangan biarkan LLM menjawab tanpa dokumen
            log.exception("pencarian RAG gagal")
            raise ExternalServiceError("rag", type(e).__name__) from e
        # Jejak audit: chunk mana yang dipakai untuk menjawab (untuk penelusuran keluhan/audit)
        self.store.audit(wa_id, "rag_retrieval", {"q": pertanyaan[:200],
                                                  "chunks": [h.chunk.id for h in hits],
                                                  "signals": [h.signals for h in hits]})
        if not hits:
            return "TIDAK DITEMUKAN di dokumen resmi BPR."
        return "\n".join(f"[{i}] (Sumber: {h.chunk.citation}) {h.chunk.text}" for i, h in enumerate(hits, 1))

    def cek_tagihan(self, nasabah_id: int, today: date) -> str:
        lines = []
        for p in self.store.pinjaman_nasabah(nasabah_id):
            jt = date.fromisoformat(p["jatuh_tempo"])
            telat = max((today - jt).days, 0)
            denda = p["tunggakan"] * DENDA_PER_HARI * telat
            status = f"terlambat {telat} hari" if telat else f"jatuh tempo {jt.isoformat()}"
            lines.append(
                f"Rekening {mask(p['no_rekening'])}: angsuran {rupiah(p['angsuran'])}/bulan, {status}, "
                f"tunggakan {rupiah(p['tunggakan'])}, denda {rupiah(denda)}, "
                f"total harus dibayar {rupiah(p['tunggakan'] + denda) if telat else rupiah(p['angsuran'])}."
            )
        return "\n".join(lines) or "Tidak ada pinjaman aktif."

    def catat_janji_bayar(self, nasabah, tanggal: str, jumlah: int, today: date) -> str:
        try:
            tgl = date.fromisoformat(tanggal)
        except ValueError:
            return "ERROR: format tanggal harus YYYY-MM-DD"
        except TypeError:
            return "ERROR: tanggal harus berupa teks YYYY-MM-DD"
        if not today <= tgl <= today + timedelta(days=7):
            return "DITOLAK: tanggal janji bayar harus antara hari ini dan 7 hari ke depan."
        try:
            jumlah = int(jumlah)
        except (TypeError, ValueError):
            return "ERROR: jumlah harus berupa angka bulat"
        if jumlah <= 0:
            return "DITOLAK: jumlah harus lebih dari 0."
        pinjaman = self.store.pinjaman_nasabah(nasabah["id"])
        if not pinjaman:
            return "Tidak ada pinjaman aktif."
        no_rek = pinjaman[0]["no_rekening"]
        jid = self.store.tambah_janji_bayar(no_rek, tgl.isoformat(), int(jumlah))
        self.store.audit(nasabah["wa_id"], "promise_to_pay", {"rek": mask(no_rek), "tgl": tgl.isoformat(),
                                                             "jumlah": int(jumlah), "id": jid})
        return f"Janji bayar #{jid} tercatat: {rupiah(int(jumlah))} pada {tgl.isoformat()}."


def reminder_text(row, today: date) -> str:
    """Isi pengingat untuk template WhatsApp (pesan keluar wajib memakai template yang disetujui Meta)."""
    jt = date.fromisoformat(row["jatuh_tempo"])
    telat = (today - jt).days
    if telat > 0:
        return (f"Yth. {row['nama']}, angsuran rekening {mask(row['no_rekening'])} terlambat {telat} hari "
                f"dengan tunggakan {rupiah(row['tunggakan'])}. Balas pesan ini untuk cek tagihan atau janji bayar.")
    return (f"Yth. {row['nama']}, angsuran {rupiah(row['angsuran'])} untuk rekening {mask(row['no_rekening'])} "
            f"jatuh tempo pada {jt.isoformat()}. Terima kasih.")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")
