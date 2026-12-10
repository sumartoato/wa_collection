"""Migration database sederhana untuk PostgreSQL: file SQL bernomor + tabel schema_migrations.

Aturan:
- File di db/migrations/ diberi nama NNN_deskripsi.sql dan dijalankan berurutan.
- Setiap file dijalankan sekali saja, di dalam satu transaksi (gagal = rollback, tidak setengah jadi).
- Versi + checksum dicatat di schema_migrations. Jika file yang SUDAH dijalankan diubah,
  migrate berhenti dengan error: perubahan skema harus lewat file migration baru.
- pg_advisory_lock mencegah dua proses (mis. dua container app) menjalankan migration bersamaan.
"""
import hashlib
import logging
import time
from pathlib import Path

from app.errors import DatabaseError

_log = logging.getLogger("migrate")

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "db" / "migrations"
LOCK_ID = 7_202_612  # angka bebas, unik untuk aplikasi ini


class MigrationError(DatabaseError):
    pass


def _files() -> list[tuple[str, Path, str]]:
    out = []
    for f in sorted(MIGRATIONS_DIR.glob("*.sql")):
        try:
            sql = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise MigrationError(f"gagal membaca file migration {f.name}: {e}") from e
        out.append((f.stem, f, hashlib.sha256(sql.encode()).hexdigest()))
    return out


def migrate(url: str, log=print) -> list[str]:
    """Jalankan migration yang belum diterapkan. Return daftar versi yang baru dijalankan."""
    import psycopg

    applied_now = []
    try:
        _migrate(psycopg, url, log, applied_now)
    except MigrationError:
        raise
    except psycopg.Error as e:
        msg = (str(e).strip().splitlines() or [type(e).__name__])[0]
        _log.error("migration gagal: %s", msg, exc_info=True)
        raise MigrationError(f"migration gagal: {msg}") from e
    return applied_now


def _migrate(psycopg, url: str, log, applied_now: list[str]) -> None:
    with psycopg.connect(url, autocommit=True, connect_timeout=10) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_ID,))
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
                                version    TEXT PRIMARY KEY,
                                checksum   TEXT NOT NULL,
                                applied_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
            done = dict(conn.execute("SELECT version, checksum FROM schema_migrations").fetchall())
            for version, path, checksum in _files():
                if version in done:
                    if done[version] != checksum:
                        raise MigrationError(
                            f"{path.name} sudah pernah dijalankan tetapi isinya berubah. "
                            "Jangan ubah migration lama; buat file migration baru.")
                    continue
                start = time.perf_counter()
                try:
                    with conn.transaction():  # gagal = rollback seluruh file
                        conn.execute(path.read_text(encoding="utf-8"))
                        conn.execute("INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                                     (version, checksum))
                except psycopg.Error as e:
                    msg = (str(e).strip().splitlines() or [type(e).__name__])[0]
                    _log.error("migration %s gagal dan di-rollback: %s", path.name, msg, exc_info=True)
                    raise MigrationError(f"{path.name} gagal (di-rollback): {msg}") from e
                applied_now.append(version)
                log(f"migration diterapkan: {version} ({(time.perf_counter() - start) * 1000:.0f} ms)")
        finally:
            try:
                conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_ID,))
            except psycopg.Error:
                _log.warning("gagal melepas advisory lock migration (lepas otomatis saat koneksi ditutup)")


def status(url: str) -> list[tuple[str, str]]:
    """[(versi, 'applied'|'pending'), ...]"""
    import psycopg

    with psycopg.connect(url) as conn:
        exists = conn.execute("SELECT to_regclass('schema_migrations')").fetchone()[0]
        done = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")} if exists else set()
    return [(v, "applied" if v in done else "pending") for v, _, _ in _files()]
