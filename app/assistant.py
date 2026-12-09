"""Asisten collection: LLM + tool calling, tanpa framework.

Poin desain:
- Nasabah diidentifikasi dari nomor WhatsApp. Tools HANYA bisa melihat data nasabah itu
  (LLM tidak bisa diminta "cek tagihan orang lain").
- Jawaban soal kebijakan diambil dari dokumen (RAG), bukan dari ingatan model.
- Setiap aksi dicatat di audit_log. Nomor rekening disamarkan di log.
"""
import json
import os
from datetime import date, datetime, timedelta

from app.rag import HybridRetriever
from app.store import Store

MAX_STEPS = 5
DENDA_PER_HARI = 0.001  # 0,1% per hari dari tunggakan

SYSTEM_PROMPT = """Kamu asisten WhatsApp resmi BPR Maju Sejahtera untuk nasabah kredit.
Nasabah yang sedang chat: {nama}. Hari ini: {today}.

Aturan:
- Bahasa Indonesia yang sopan, singkat (maks 4 kalimat), cocok untuk WhatsApp.
- Data tagihan WAJIB dari tool `cek_tagihan`. Jangan mengarang angka.
- Pertanyaan soal aturan, kebijakan, layanan, atau prosedur WAJIB dijawab dari tool `cari_kebijakan`,
  HANYA berdasarkan hasilnya, dan akhiri dengan sumbernya, mis. "(Sumber: Kebijakan Penagihan › Denda keterlambatan)".
- Jika `cari_kebijakan` mengembalikan TIDAK DITEMUKAN, katakan informasinya tidak tersedia dan arahkan ke
  customer service 021-555-0123. Jangan menjawab dari pengetahuan umum.
- Janji bayar dicatat dengan `catat_janji_bayar`, maksimal 7 hari dari hari ini.
- Kamu TIDAK bisa menyetujui restrukturisasi, keringanan denda, atau pelunasan; arahkan ke kantor BPR.
- Jangan pernah meminta PIN, password, atau OTP. Jangan bahas data nasabah lain.
"""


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
            self.store.audit(wa_id, "unknown_number")
            return ("Mohon maaf, nomor ini belum terdaftar sebagai nasabah. "
                    "Silakan hubungi customer service BPR di 021-555-0123.")

        self.store.audit(wa_id, "message_in", {"len": len(text)})
        msgs = self.history.setdefault(wa_id, [])
        msgs.append({"role": "user", "content": text})
        system = {"role": "system", "content": SYSTEM_PROMPT.format(nama=nasabah["nama"], today=today)}

        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=[system] + msgs[-12:], tools=TOOL_SPECS, temperature=0.2,
            )
            msg = resp.choices[0].message
            calls = msg.tool_calls or []
            if not calls:
                answer = (msg.content or "").strip()
                msgs.append({"role": "assistant", "content": answer})
                return answer

            msgs.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls
            ]})
            for c in calls:
                result = self._run_tool(nasabah, c.function.name, c.function.arguments, today)
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": result})

        return "Mohon maaf, permintaan Anda belum bisa diproses. Silakan hubungi customer service kami."

    # ------------------------------------------------------------------ tools
    def _run_tool(self, nasabah, name: str, raw_args: str, today: date) -> str:
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return "ERROR: argumen tidak valid"
        self.store.audit(nasabah["wa_id"], f"tool:{name}", args)

        if name == "cek_tagihan":
            return self.cek_tagihan(nasabah["id"], today)
        if name == "catat_janji_bayar":
            return self.catat_janji_bayar(nasabah, args.get("tanggal", ""), args.get("jumlah", 0), today)
        if name == "cari_kebijakan":
            return self.cari_kebijakan(nasabah["wa_id"], args.get("pertanyaan", ""))
        return f"ERROR: tool {name} tidak dikenal"

    def cari_kebijakan(self, wa_id: str, pertanyaan: str) -> str:
        hits = self.retriever.search(pertanyaan, k=3)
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
        if not today <= tgl <= today + timedelta(days=7):
            return "DITOLAK: tanggal janji bayar harus antara hari ini dan 7 hari ke depan."
        if int(jumlah) <= 0:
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
