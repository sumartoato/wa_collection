"""Baca/tulis JSON dengan penanganan error yang konsisten.

Semua kegagalan (file tidak ada, encoding salah, JSON rusak, tipe root salah, objek tidak bisa
diserialisasi) diubah menjadi JsonDataError dengan pesan yang menyebut sumbernya dan posisi
baris/kolom, lalu dicatat di log. Penulisan file bersifat atomik (tulis ke file sementara lalu
rename), sehingga file tidak pernah tertinggal setengah tertulis bila proses mati di tengah jalan.
"""
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from app.errors import JsonDataError

log = logging.getLogger("jsonio")


def _type_name(t) -> str:
    names = {dict: "object", list: "array"}
    return " atau ".join(names.get(x, x.__name__) for x in (t if isinstance(t, tuple) else (t,)))


def _check_type(data: Any, expect, source: str, level: int = logging.WARNING) -> Any:
    if expect is not None and not isinstance(data, expect):
        msg = f"{source}: root JSON harus {_type_name(expect)}, bukan {type(data).__name__}"
        log.log(level, msg)
        raise JsonDataError(msg, context={"source": source})
    return data


def loads(raw: str | bytes | None, *, source: str = "json", expect=None, allow_empty: bool = False,
          log_level: int = logging.WARNING) -> Any:
    """Parse JSON dari string/bytes. expect=dict/list untuk memvalidasi tipe root.
    log_level: WARNING untuk input dari luar (body request), ERROR untuk file milik aplikasi."""
    if raw is None or (isinstance(raw, (bytes, str)) and not raw.strip()):
        if allow_empty:
            return {} if expect in (None, dict) else []
        raise JsonDataError(f"{source}: data JSON kosong", context={"source": source})
    try:
        data = json.loads(raw)
    except UnicodeDecodeError as e:
        log.log(log_level, "%s: bukan teks UTF-8 (%s)", source, e.reason)
        raise JsonDataError(f"{source}: bukan teks UTF-8", context={"source": source}) from e
    except json.JSONDecodeError as e:
        log.log(log_level, "%s: JSON rusak di baris %d kolom %d: %s", source, e.lineno, e.colno, e.msg,
                extra={"ctx": {"error": "JSONDecodeError", "line": e.lineno, "col": e.colno}})
        raise JsonDataError(f"{source}: JSON rusak di baris {e.lineno} kolom {e.colno} ({e.msg})",
                            context={"source": source, "line": e.lineno, "col": e.colno}) from e
    except RecursionError as e:
        raise JsonDataError(f"{source}: JSON terlalu dalam bersarang", context={"source": source}) from e
    return _check_type(data, expect, source, log_level)


def load_file(path: str | Path, *, expect=None) -> Any:
    """Baca file JSON (UTF-8). Error file/izin/format -> JsonDataError."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8-sig")  # -sig: toleran terhadap BOM dari editor Windows
    except FileNotFoundError as e:
        log.error("file JSON tidak ditemukan: %s", p, extra={"ctx": {"error": "FileNotFoundError"}})
        raise JsonDataError(f"file JSON tidak ditemukan: {p}", context={"path": str(p)}) from e
    except PermissionError as e:
        log.error("tidak ada izin membaca file JSON: %s", p, extra={"ctx": {"error": "PermissionError"}})
        raise JsonDataError(f"tidak ada izin membaca file: {p}", context={"path": str(p)}) from e
    except UnicodeDecodeError as e:
        log.error("file JSON bukan UTF-8: %s", p)
        raise JsonDataError(f"file JSON bukan UTF-8: {p}", context={"path": str(p)}) from e
    except OSError as e:
        log.error("gagal membaca file JSON %s: %s", p, e)
        raise JsonDataError(f"gagal membaca file JSON {p}: {e}", context={"path": str(p)}) from e
    data = loads(text, source=str(p), expect=expect, log_level=logging.ERROR)
    log.debug("file JSON dibaca: %s", p)
    return data


def dumps(obj: Any, **kw) -> str:
    """Serialisasi aman: tanggal/Decimal/objek lain jadi string, bukan TypeError di tengah proses."""
    try:
        return json.dumps(obj, ensure_ascii=False, default=str, **kw)
    except (TypeError, ValueError) as e:  # mis. NaN dengan allow_nan=False, kunci dict bukan string
        log.error("gagal serialisasi JSON: %s", e)
        raise JsonDataError(f"gagal serialisasi JSON: {e}") from e


def write_file(path: str | Path, obj: Any, *, indent: int = 2) -> None:
    """Tulis JSON secara atomik: file lama tetap utuh bila terjadi error di tengah penulisan."""
    p = Path(path)
    text = dumps(obj, indent=indent)
    tmp = None
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=p.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
        tmp = None
        log.info("file JSON ditulis: %s (%d byte)", p, len(text))
    except OSError as e:
        log.error("gagal menulis file JSON %s: %s", p, e)
        raise JsonDataError(f"gagal menulis file JSON {p}: {e}", context={"path": str(p)}) from e
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
