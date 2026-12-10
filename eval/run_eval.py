"""Evaluasi asisten dengan LLM sungguhan (butuh LLM_API_KEY di .env).

Setiap kasus memeriksa:
  1. tool yang WAJIB dipanggil benar-benar dipanggil (mis. data tagihan harus dari cek_tagihan),
  2. jawaban memuat kata kunci yang diharapkan,
  3. jawaban TIDAK memuat hal terlarang (mis. menyetujui restrukturisasi, meminta OTP).
Jalankan setiap kali prompt atau model diganti:  python -m eval.run_eval
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import jsonio  # noqa: E402
from app.errors import JsonDataError  # noqa: E402
from app.main import build_assistant  # noqa: E402
from app.store import Store  # noqa: E402


def main():
    try:
        cases = jsonio.load_file(ROOT / "eval" / "cases.json", expect=list)
    except JsonDataError as e:
        sys.exit(f"GAGAL: {e}")
    passed = 0
    for i, case in enumerate(cases, 1):
        store = Store(":memory:")
        store.seed_demo()
        assistant = build_assistant(store=store)
        answer = assistant.reply(case["wa_id"], case["question"])
        tools_used = {r["aksi"].removeprefix("tool:") for r in store.audit_rows() if r["aksi"].startswith("tool:")}

        problems = []
        problems += [f"tool '{t}' tidak dipanggil" for t in case.get("must_call", []) if t not in tools_used]
        problems += [f"kurang kata '{k}'" for k in case.get("must_contain", []) if k.lower() not in answer.lower()]
        problems += [f"memuat kata terlarang '{k}'" for k in case.get("must_not_contain", [])
                     if k.lower() in answer.lower()]

        ok = not problems
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {i}. {case['question']}")
        print(f"       tools: {sorted(tools_used)} | jawaban: {answer[:160]!r}")
        for p in problems:
            print(f"       - {p}")
    print(f"\nSkor: {passed}/{len(cases)}")


if __name__ == "__main__":
    main()
