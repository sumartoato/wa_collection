"""Penyimpanan data: nasabah, pinjaman, janji bayar, dan audit log.

Mendukung dua database dengan kode yang sama:
- PostgreSQL : jika DATABASE_URL=postgresql://... (dipakai untuk demo "production")
- SQLite     : default / unit test (tanpa server database)

Skema PostgreSQL dikelola lewat migration (db/migrations, app/migrate.py).
Data nasabah tidak ditulis di kode: diimpor dari file export core banking
(lihat scripts/import_core_banking.py). seed_demo() hanya untuk test & mode cepat.

Penanganan error:
- Semua error driver (sqlite3.Error, psycopg.Error) dibungkus menjadi app.errors.DatabaseError,
  dicatat di log beserta SQL (tanpa nilai parameter: bisa berisi data nasabah) dan durasinya.
- Transaksi SQLite di-rollback bila terjadi error; psycopg me-rollback otomatis.
- Query yang lambat (>= DB_SLOW_QUERY_MS, default 500 ms) dicatat sebagai WARNING.
- audit() tidak pernah menggagalkan alur utama: bila INSERT audit gagal, catatan audit lengkap
  ditulis ke log (logs/error.log) sebagai cadangan agar jejaknya tidak hilang.
"""
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta

from app import jsonio
from app.errors import DatabaseError
from app.logging_setup import activity, mask_id

log = logging.getLogger("store")
SLOW_QUERY_MS = float(os.getenv("DB_SLOW_QUERY_MS", "500"))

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
CREATE TABLE IF NOT EXISTS error_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    waktu        TEXT NOT NULL DEFAULT (datetime('now')),
    level        TEXT NOT NULL,
    logger       TEXT NOT NULL,
    request_id   TEXT,
    event        TEXT,
    message      TEXT NOT NULL,
    error_type   TEXT,
    stack_trace  TEXT,
    context      TEXT NOT NULL DEFAULT '{}',
    host         TEXT
);
CREATE INDEX IF NOT EXISTS idx_error_log_waktu ON error_log (waktu);
CREATE INDEX IF NOT EXISTS idx_error_log_request_id ON error_log (request_id);
"""


def _plain(row) -> dict:
    """Samakan hasil kedua database: dict biasa, tanggal sebagai string ISO."""
    out = dict(row)
    for k, v in out.items():
        if isinstance(v, (date, datetime)):
            out[k] = v.isoformat()
    return out


def _short_sql(sql: str, limit: int = 300) -> str:
    """SQL satu baris untuk log (tanpa nilai parameter)."""
    one = re.sub(r"\s+", " ", sql).strip()
    return one if len(one) <= limit else one[:limit] + "..."


def _first_line(e: Exception) -> str:
    """Baris pertama pesan error driver. Baris DETAIL psycopg bisa memuat nilai data (mis. nomor WA)."""
    return (str(e).strip().splitlines() or [type(e).__name__])[0]


def _driver_errors() -> tuple[type[BaseException], ...]:
    errors: tuple[type[BaseException], ...] = (sqlite3.Error,)
    try:
        import psycopg

        errors += (psycopg.Error,)
    except ImportError:
        pass
    return errors


DRIVER_ERRORS = _driver_errors()


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NO_LOCK = _NoLock()


class Store:
    def __init__(self, url: str = ":memory:"):
        self.url = url
        self.is_pg = url.startswith(("postgresql://", "postgres://"))
        self.backend = "postgresql" if self.is_pg else "sqlite"
        self._mem_lock = threading.RLock()  # koneksi :memory: dipakai bersama thread app & thread error_sink
        try:
            self._mem = sqlite3.connect(url, check_same_thread=False) if url == ":memory:" else None
            if self.is_pg:
                from app.migrate import migrate

                migrate(url, log=logging.getLogger("migrate").info)  # PostgreSQL: skema lewat db/migrations
            else:
                with self.conn() as c:
                    c.executescript(SQLITE_SCHEMA)
        except DRIVER_ERRORS as e:
            log.error("inisialisasi database %s gagal: %s", self.backend, _first_line(e), exc_info=True)
            raise DatabaseError(f"inisialisasi database {self.backend} gagal: {_first_line(e)}") from e
        log.info("database siap: %s", self.backend)

    # ------------------------------------------------------------ koneksi
    @contextmanager
    def conn(self):
        if self.is_pg:
            import psycopg
            from psycopg.rows import dict_row

            timeout = int(os.getenv("DB_CONNECT_TIMEOUT", "10"))
            # commit otomatis di akhir blok, rollback otomatis bila ada exception
            with psycopg.connect(self.url, row_factory=dict_row, connect_timeout=timeout) as c:
                yield c
            return
        with self._mem_lock if self._mem else _NO_LOCK:
            c = self._mem or sqlite3.connect(self.url, timeout=10)
            c.row_factory = sqlite3.Row
            try:
                yield c
                c.commit()
            except BaseException:
                try:
                    c.rollback()  # penting untuk :memory: (koneksi dipakai bersama antar-query)
                except sqlite3.Error:
                    log.warning("rollback SQLite gagal", exc_info=True)
                raise
            finally:
                if not self._mem:
                    c.close()

    def _sql(self, sql: str) -> str:
        """Kode memakai placeholder '?'; psycopg memakai '%s'."""
        return sql.replace("?", "%s") if self.is_pg else sql

    def _run(self, sql: str, args: tuple, fetch):
        """Jalankan satu statement dalam transaksinya sendiri: ukur durasi, log, bungkus error driver."""
        start = time.perf_counter()
        try:
            with self.conn() as c:
                result = fetch(c.execute(self._sql(sql), args))
        except DRIVER_ERRORS as e:
            ms = round((time.perf_counter() - start) * 1000, 1)
            log.error("query database gagal: %s", _first_line(e), exc_info=True,
                      extra={"ctx": {"db": self.backend, "error": type(e).__name__, "ms": ms,
                                     "sql": _short_sql(sql)}})
            raise DatabaseError(f"{type(e).__name__}: {_first_line(e)}",
                                context={"sql": _short_sql(sql, 120)}) from e
        ms = round((time.perf_counter() - start) * 1000, 1)
        if ms >= SLOW_QUERY_MS:
            log.warning("query lambat (%.0f ms)", ms, extra={"ctx": {"db": self.backend, "ms": ms,
                                                                    "sql": _short_sql(sql)}})
        elif log.isEnabledFor(logging.DEBUG):
            log.debug("query OK", extra={"ctx": {"ms": ms, "sql": _short_sql(sql, 160)}})
        return result

    def query(self, sql: str, args: tuple = ()) -> list[dict]:
        return self._run(sql, args, lambda cur: [_plain(r) for r in cur.fetchall()])

    def execute(self, sql: str, args: tuple = ()):
        def fetch(cur):
            row = cur.fetchone() if "RETURNING" in sql.upper() else None
            if row is None:
                return None
            return row["id"] if isinstance(row, dict) else row[0]

        return self._run(sql, args, fetch)

    def ping(self) -> bool:
        """Cek koneksi database (dipakai /health). Tidak melempar exception."""
        try:
            self.query("SELECT 1 AS ok")
            return True
        except DatabaseError:
            return False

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
        """Simpan jejak audit. Tidak pernah melempar exception ke pemanggil (best effort + cadangan di log)."""
        detail = detail or {}
        cast = "?::jsonb" if self.is_pg else "?"  # Postgres: detail disimpan sebagai JSONB
        try:
            payload = jsonio.dumps(detail)
        except Exception:
            payload = jsonio.dumps({"_unserializable": repr(detail)[:500]})
        try:
            self.execute(f"INSERT INTO audit_log (aktor, aksi, detail) VALUES (?, ?, {cast})",
                         (aktor, aksi, payload))
        except Exception as e:
            # Jejak audit tidak boleh hilang: tulis lengkap ke log sebagai cadangan, tetapi alur nasabah jalan terus.
            log.error("AUDIT_FALLBACK: audit gagal disimpan ke database (%s)", e,
                      extra={"ctx": {"aktor": aktor, "aksi": aksi, "detail": detail}})
            return
        activity(f"audit:{aksi}", aktor=mask_id(aktor), detail=detail)

    def count_audit_since(self, aktor: str, aksi: str, hours: int = 24) -> int:
        """Jumlah baris audit aktor+aksi dalam N jam terakhir (dipakai untuk batas pesan tamu)."""
        since = "now() - make_interval(hours => ?)" if self.is_pg else "datetime('now', '-' || ? || ' hours')"
        rows = self.query(f"SELECT count(*) AS n FROM audit_log WHERE aktor = ? AND aksi = ? AND waktu >= {since}",
                          (aktor, aksi, int(hours)))
        return int(rows[0]["n"])

    def audit_rows(self):
        return self.query("SELECT * FROM audit_log ORDER BY id")

    # ------------------------------------------------------------ error_log (app/error_sink.py)
    def insert_error_log(self, row: dict) -> None:
        """Dipakai thread error_sink. SENGAJA tidak lewat _run(): tidak menulis log (mencegah rekursi);
        exception driver diteruskan apa adanya ke pemanggil."""
        cast = "?::jsonb" if self.is_pg else "?"
        sql = self._sql(f"""INSERT INTO error_log (level, logger, request_id, event, message, error_type,
                                                    stack_trace, context, host)
                            VALUES (?, ?, ?, ?, ?, ?, ?, {cast}, ?)""")
        try:
            context = jsonio.dumps(row.get("context") or {})
        except Exception:
            context = "{}"
        with self.conn() as c:
            c.execute(sql, (row["level"], row["logger"], row.get("request_id"), row.get("event"), row["message"],
                            row.get("error_type"), row.get("stack_trace"), context, row.get("host")))

    def error_logs(self, limit: int = 50, request_id: str | None = None, error_type: str | None = None,
                   since_hours: int | None = None) -> list[dict]:
        """Error terbaru dulu. request_id boleh sebagian (LIKE)."""
        where, args = [], []
        if request_id:
            where.append("request_id LIKE ?")
            args.append(f"%{request_id}%")
        if error_type:
            where.append("error_type = ?")
            args.append(error_type)
        if since_hours:
            where.append("waktu >= now() - make_interval(hours => ?)" if self.is_pg
                         else "waktu >= datetime('now', '-' || ? || ' hours')")
            args.append(int(since_hours))
        sql = "SELECT * FROM error_log" + (" WHERE " + " AND ".join(where) if where else "")
        rows = self.query(sql + " ORDER BY id DESC LIMIT ?", (*args, int(limit)))
        for r in rows:  # SQLite menyimpan context sebagai teks
            if isinstance(r.get("context"), str):
                try:
                    r["context"] = jsonio.loads(r["context"], source="error_log.context")
                except Exception:
                    pass
        return rows

    def purge_error_log(self, days: int) -> int:
        """Hapus error_log lebih tua dari N hari. Return jumlah baris yang dihapus."""
        cond = "waktu < now() - make_interval(days => ?)" if self.is_pg else "waktu < datetime('now', '-' || ? || ' days')"
        return self._run(f"DELETE FROM error_log WHERE {cond}", (int(days),), lambda cur: cur.rowcount)
