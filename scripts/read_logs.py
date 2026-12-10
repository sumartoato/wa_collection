"""Baca file log JSON (logs/*.log) dalam format yang mudah dibaca manusia. Tidak butuh jq.

    python -m scripts.read_logs                          # 30 baris terakhir error.log
    python -m scripts.read_logs --file app -n 100        # 100 baris terakhir app.log
    python -m scripts.read_logs --file activity --event llm_call
    python -m scripts.read_logs --request-id sim-04      # satu request di semua file log
    python -m scripts.read_logs --level WARNING          # WARNING ke atas
    python -m scripts.read_logs --grep database --detail # cari teks, tampilkan konteks + stack trace
    python -m scripts.read_logs --follow                 # pantau terus (seperti tail -f)
    python -m scripts.read_logs --date 2026-12-09        # file hasil rotasi tanggal tertentu

    python -m scripts.read_logs --db                     # 30 error terbaru dari TABEL error_log
    python -m scripts.read_logs --db --request-id sim-03 --detail
    python -m scripts.read_logs --db --error-type OperationalError --hours 24
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}
COLORS = {"DEBUG": "\033[90m", "INFO": "\033[0m", "WARNING": "\033[33m", "ERROR": "\033[31m", "CRITICAL": "\033[41m"}
RESET = "\033[0m"


def log_dir() -> Path:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    d = os.getenv("LOG_DIR") or "logs"
    return Path(d) if Path(d).is_absolute() else ROOT / d


def parse(line: str) -> dict | None:
    line = line.strip()
    if not line:
        return None
    try:
        rec = json.loads(line)
        return rec if isinstance(rec, dict) else None
    except json.JSONDecodeError:  # baris bukan JSON (mis. log lama): tampilkan apa adanya
        return {"ts": "", "level": "INFO", "logger": "-", "request_id": "-", "msg": line}


def match(rec: dict, a) -> bool:
    if LEVELS.get(rec.get("level", "INFO"), 20) < LEVELS[a.level]:
        return False
    if a.request_id and a.request_id not in str(rec.get("request_id", "")):
        return False
    if a.event and a.event not in str(rec.get("event") or ""):
        return False
    if a.grep and a.grep.lower() not in json.dumps(rec, ensure_ascii=False).lower():
        return False
    return True


def show(rec: dict, a, file_label: str = "") -> None:
    lvl = rec.get("level", "INFO")
    color = COLORS.get(lvl, "") if a.color else ""
    reset = RESET if a.color else ""
    ts = rec.get("ts", "")[:23].replace("T", " ")
    prefix = f"{file_label:<9}" if file_label else ""
    print(f"{prefix}{color}{ts} {lvl:<8}{reset} [{rec.get('request_id', '-')}] {rec.get('logger', '-')}: "
          f"{rec.get('msg', '')}")
    ctx = rec.get("ctx")
    if ctx:
        if a.detail:
            for k, v in ctx.items():
                print(f"{'':<4}{k}: {json.dumps(v, ensure_ascii=False, default=str)}")
        else:
            print(f"{'':<4}" + " ".join(f"{k}={json.dumps(v, ensure_ascii=False, default=str)}"
                                        for k, v in ctx.items())[:300])
    if rec.get("exc"):
        if a.detail:
            print("\n".join(f"{'':<4}| {line}" for line in rec["exc"].splitlines()))
        else:
            last = rec["exc"].strip().splitlines()[-1]
            print(f"{'':<4}exception: {last}   (pakai --detail untuk stack trace)")


def read(path: Path) -> list[dict]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [r for r in map(parse, f) if r]
    except FileNotFoundError:
        return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", choices=["error", "app", "activity"], default="error")
    ap.add_argument("-n", "--tail", type=int, default=30, help="jumlah baris terakhir (0 = semua)")
    ap.add_argument("--level", default="DEBUG", type=str.upper, choices=list(LEVELS))
    ap.add_argument("--request-id", help="telusuri satu request di app.log (berisi semua log; sebagian id juga boleh)")
    ap.add_argument("--event", help="filter event activity, mis. llm_call, message_failed")
    ap.add_argument("--grep", help="cari teks bebas")
    ap.add_argument("--date", help="baca file rotasi, mis. 2026-12-09 -> error.log.2026-12-09")
    ap.add_argument("--detail", action="store_true", help="tampilkan semua konteks + stack trace")
    ap.add_argument("--follow", "-f", action="store_true", help="pantau baris baru terus-menerus")
    ap.add_argument("--no-color", dest="color", action="store_false")
    ap.add_argument("--db", action="store_true", help="baca dari tabel error_log (DATABASE_URL/DB_PATH di .env)")
    ap.add_argument("--error-type", help="(--db) filter nama exception, mis. TimeoutError")
    ap.add_argument("--hours", type=int, help="(--db) hanya N jam terakhir")
    a = ap.parse_args()
    if a.color and os.name == "nt":
        os.system("")  # aktifkan warna ANSI di terminal Windows
    if a.db:
        return read_db(a)

    d = log_dir()
    suffix = f".{a.date}" if a.date else ""
    if a.request_id:  # satu request: gabungkan app.log (sudah berisi semua) - urut waktu
        files = [d / f"app.log{suffix}"]
    else:
        files = [d / f"{a.file}.log{suffix}"]
    if not any(f.exists() for f in files):
        sys.exit(f"File log tidak ada: {', '.join(map(str, files))}\n"
                 f"(folder log: {d}; belum ada error tercatat, atau LOG_DIR berbeda)")

    recs = [r for f in files for r in read(f) if match(r, a)]
    if a.tail:
        recs = recs[-a.tail:]
    print(f"== {', '.join(str(f) for f in files)} | {len(recs)} baris ==")
    for r in recs:
        show(r, a)

    if a.follow:
        path = files[0]
        with open(path, encoding="utf-8", errors="replace") as f:
            f.seek(0, os.SEEK_END)
            try:
                while True:
                    line = f.readline()
                    if not line:
                        time.sleep(0.5)
                        continue
                    rec = parse(line)
                    if rec and match(rec, a):
                        show(rec, a)
            except KeyboardInterrupt:
                pass


def read_db(a) -> None:
    sys.path.insert(0, str(ROOT))
    log_dir()  # memuat .env
    from app.errors import AppError
    from app.store import Store

    url = os.getenv("DATABASE_URL") or os.getenv("DB_PATH", str(ROOT / "data" / "collection.db"))
    try:
        rows = Store(url).error_logs(limit=a.tail or 1000, request_id=a.request_id, error_type=a.error_type,
                                     since_hours=a.hours)
    except AppError as e:
        sys.exit(f"Tidak bisa membaca tabel error_log: {e.message}\n(database mati? error tetap ada di logs/error.log)")
    if a.grep:
        rows = [r for r in rows if a.grep.lower() in json.dumps(r, ensure_ascii=False, default=str).lower()]
    print(f"== tabel error_log ({'PostgreSQL' if url.startswith('postgres') else 'SQLite'}) | {len(rows)} baris ==")
    for r in reversed(rows):  # tampilkan urut waktu (lama -> baru)
        show({"ts": str(r["waktu"]), "level": r["level"], "logger": r["logger"],
              "request_id": r["request_id"] or "-", "msg": f"#{r['id']} {r['message']}",
              "ctx": {**({"error_type": r["error_type"]} if r["error_type"] else {}), **(r["context"] or {})},
              "exc": r["stack_trace"]}, a)


if __name__ == "__main__":
    main()
