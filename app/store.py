"""Penyimpanan data: nasabah, pinjaman, janji bayar, dan audit log.

Mendukung dua database dengan kode yang sama:
- PostgreSQL : jika DATABASE_URL=postgresql://... (dipakai untuk demo "production")
- SQLite     : default / unit test (tanpa server database)

Skema PostgreSQL dikelola lewat migration (db/migrations, app/migrate.py).
Data nasabah tidak ditulis di kode: diimpor dari file export core banking
(lihat scripts/import_core_banking.py). seed_demo() hanya untuk test & mode cepat.
"""
import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS nasabah (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    cif       TEXT NOT NULL UNIQUE,         -- nomor CIF dari core banking
    nama      TEXT NOT NULL,
    wa_id     TEXT NOT NULL UNIQUE          -- nomor WhatsApp terdaftar, format 628xxx
);
CREATE TABLE IF NOT EXISTS pinjaman (
    no_rekening   TEXT PRIMARY KEY,
    nasabah_id    INTEGER NOT NULL REFERENCES nasabah(id),
    angsuran      INTEGER NOT NULL CHECK (angsuran > 0),
    jatuh_tempo   TEXT NOT NULL,
    tunggakan     INTEGER NOT NULL DEFAULT 0 CHECK (tunggakan >= 0),
    sisa_pokok    INTEGER NOT NULL CHECK (sisa_pokok >= 0)
);
CREATE TABLE IF NOT EXISTS janji_bayar (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    no_rekening   TEXT NOT NULL REFERENCES pinjaman(no_rekening),
    tanggal_janji TEXT NOT NULL,
    jumlah        INTEGER NOT NULL CHECK (jumlah > 0),
    dibuat        TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS audit_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    waktu     TEXT NOT NULL DEFAULT (datetime('now')),
    aktor     TEXT NOT NULL,
    aksi      TEXT NOT NULL,
    detail    TEXT
);
CREATE TABLE IF NOT EXISTS processed_messages (
    message_id   TEXT PRIMARY KEY,
    wa_id        TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'received' CHECK (status IN ('received', 'done', 'failed')),
    received_at  TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at  TEXT
);
"""


def _plain(row) -> dict:
    """Samakan hasil kedua database: dict biasa, tanggal sebagai string ISO."""
    out = dict(row)
    for k, v in out.items():
        if isinstance(v, (date, datetime)):
            out[k] = v.isoformat()
    return out


class Store:
    def __init__(self, url: str = ":memory:"):
        self.url = url
        self.is_pg = url.startswith(("postgresql://", "postgres://"))
        self._mem = sqlite3.connect(url, check_same_thread=False) if url == ":memory:" else None
        if self.is_pg:
            from app.migrate import migrate

            migrate(url, log=logging.getLogger("migrate").info)  # PostgreSQL: skema lewat db/migrations
        else:
            with self.conn() as c:
                c.executescript(SQLITE_SCHEMA)

    # ------------------------------------------------------------ koneksi
    @contextmanager
    def conn(self):
        if self.is_pg:
            import psycopg
            from psycopg.rows import dict_row

            with psycopg.connect(self.url, row_factory=dict_row) as c:  # commit otomatis di akhir blok
                yield c
            return
        c = self._mem or sqlite3.connect(self.url)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            if not self._mem:
                c.close()

    def _sql(self, sql: str) -> str:
        """Kode memakai placeholder '?'; psycopg memakai '%s'."""
        return sql.replace("?", "%s") if self.is_pg else sql

    def query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.conn() as c:
            return [_plain(r) for r in c.execute(self._sql(sql), args).fetchall()]

    def execute(self, sql: str, args: tuple = ()):
        with self.conn() as c:
            cur = c.execute(self._sql(sql), args)
            row = cur.fetchone() if "RETURNING" in sql.upper() else None
            if row is None:
                return None
            return row["id"] if isinstance(row, dict) else row[0]

    # ------------------------------------------------------------ seed (test / mode cepat)
    def seed_demo(self, today: date | None = None) -> None:
        today = today or date.today()
        if self.query("SELECT 1 FROM nasabah LIMIT 1"):
            return
        for cif, nama, wa in [("CIF0001", "Ibu Rina", "6281200000001"),
                              ("CIF0002", "Bapak Joko", "6281200000002"),
                              ("CIF0003", "Ibu Dewi", "6281200000003")]:
            self.upsert_nasabah(cif, nama, wa)
        for rek, cif, angsuran, hari, tunggakan, pokok in [
            ("0012345601", "CIF0001", 1_500_000, +3, 0, 18_000_000),           # lancar, H-3
            ("0012345602", "CIF0002", 2_000_000, -12, 2_000_000, 30_000_000),  # telat 12 hari
            ("0012345603", "CIF0003", 1_200_000, -40, 2_400_000, 9_000_000),   # telat 40 hari
        ]:
            self.upsert_pinjaman(rek, cif, angsuran, (today + timedelta(days=hari)).isoformat(), tunggakan, pokok)

    # ------------------------------------------------------------ import (upsert)
    def upsert_nasabah(self, cif: str, nama: str, wa_id: str) -> None:
        self.execute(
            """INSERT INTO nasabah (cif, nama, wa_id) VALUES (?, ?, ?)
               ON CONFLICT (cif) DO UPDATE SET nama = excluded.nama, wa_id = excluded.wa_id""",
            (cif, nama, wa_id),
        )

    def upsert_pinjaman(self, no_rek: str, cif: str, angsuran: int, jatuh_tempo: str,
                        tunggakan: int, sisa_pokok: int) -> bool:
        """Return False jika CIF belum ada."""
        n = self.query("SELECT id FROM nasabah WHERE cif = ?", (cif,))
        if not n:
            return False
        self.execute(
            """INSERT INTO pinjaman (no_rekening, nasabah_id, angsuran, jatuh_tempo, tunggakan, sisa_pokok)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT (no_rekening) DO UPDATE SET angsuran = excluded.angsuran,
                 jatuh_tempo = excluded.jatuh_tempo, tunggakan = excluded.tunggakan,
                 sisa_pokok = excluded.sisa_pokok""",
            (no_rek, n[0]["id"], angsuran, jatuh_tempo, tunggakan, sisa_pokok),
        )
        return True

    # ------------------------------------------------------------ queries
    def nasabah_by_wa(self, wa_id: str):
        rows = self.query("SELECT * FROM nasabah WHERE wa_id = ?", (wa_id,))
        return rows[0] if rows else None

    def pinjaman_nasabah(self, nasabah_id: int):
        return self.query("SELECT * FROM pinjaman WHERE nasabah_id = ? ORDER BY no_rekening", (nasabah_id,))

    def pinjaman_jatuh_tempo(self, dalam_hari: int, today: date | None = None):
        """Pinjaman yang jatuh tempo dalam N hari ke depan, atau sudah menunggak."""
        batas = ((today or date.today()) + timedelta(days=dalam_hari)).isoformat()
        return self.query(
            """SELECT p.*, n.nama, n.wa_id FROM pinjaman p JOIN nasabah n ON n.id = p.nasabah_id
               WHERE p.jatuh_tempo <= ? ORDER BY p.jatuh_tempo""", (batas,))

    def tambah_janji_bayar(self, no_rekening: str, tanggal: str, jumlah: int) -> int:
        return self.execute(
            "INSERT INTO janji_bayar (no_rekening, tanggal_janji, jumlah) VALUES (?, ?, ?) RETURNING id",
            (no_rekening, tanggal, jumlah),
        )

    def janji_bayar(self, no_rekening: str):
        return self.query("SELECT * FROM janji_bayar WHERE no_rekening = ?", (no_rekening,))

    # ------------------------------------------------------------ dedup webhook
    def claim_message(self, message_id: str, wa_id: str) -> bool:
        """True jika pesan ini BARU dan boleh diproses; False jika duplikat (retry dari Meta).
        Atomik karena message_id adalah PRIMARY KEY."""
        return self.execute(
            """INSERT INTO processed_messages (message_id, wa_id) VALUES (?, ?)
               ON CONFLICT (message_id) DO NOTHING RETURNING message_id AS id""",
            (message_id, wa_id),
        ) is not None

    def finish_message(self, message_id: str, ok: bool) -> None:
        now = "now()" if self.is_pg else "datetime('now')"
        self.execute(f"UPDATE processed_messages SET status = ?, finished_at = {now} WHERE message_id = ?",
                     ("done" if ok else "failed", message_id))

    def audit(self, aktor: str, aksi: str, detail: dict | None = None) -> None:
        cast = "?::jsonb" if self.is_pg else "?"  # Postgres: detail disimpan sebagai JSONB
        self.execute(f"INSERT INTO audit_log (aktor, aksi, detail) VALUES (?, ?, {cast})",
                     (aktor, aksi, json.dumps(detail or {})))

    def count_audit_since(self, aktor: str, aksi: str, hours: int = 24) -> int:
        """Jumlah baris audit aktor+aksi dalam N jam terakhir (dipakai untuk batas pesan tamu)."""
        since = "now() - make_interval(hours => ?)" if self.is_pg else "datetime('now', '-' || ? || ' hours')"
        rows = self.query(f"SELECT count(*) AS n FROM audit_log WHERE aktor = ? AND aksi = ? AND waktu >= {since}",
                          (aktor, aksi, int(hours)))
        return int(rows[0]["n"])

    def audit_rows(self):
        return self.query("SELECT * FROM audit_log ORDER BY id")
