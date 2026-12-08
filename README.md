# WA Collection Assistant (FastAPI + LLM)

Sample project: WhatsApp collection assistant for a BPR, built with FastAPI and an LLM with tool calling. Built as a learning/demo project — all customer data is fictional.

## What it does

A borrower chats on WhatsApp. The assistant:
- checks **their own** loan: installment, due date, days past due, penalty (`cek_tagihan`),
- records a **promise to pay** within 7 days (`catat_janji_bayar`),
- answers policy questions from the BPR's policy document via retrieval (`cari_kebijakan`),
- refuses what it must not do: approve restructuring, ask for OTP/PIN, or show another borrower's data.

A daily job sends **due-date / overdue reminders** with an approved WhatsApp template.

## Architecture

```
WhatsApp ──► POST /webhook (verify X-Hub-Signature-256, return 200 fast)
                 │  background task
                 ▼
         CollectionAssistant.reply(wa_id, text)
           ├─ identify borrower by wa_id (unknown number → no LLM call)
           ├─ LLM (OpenAI-compatible: DeepSeek / OpenAI) with tool calling, max 5 steps
           │    ├─ cek_tagihan        → SQLite (loan data from core banking export)
           │    ├─ catat_janji_bayar  → SQLite (validated: ≤ 7 days, amount > 0)
           │    └─ cari_kebijakan     → BM25 retrieval over data/kebijakan_collection.md
           └─ every step → audit_log (account numbers masked)
                 ▼
         whatsapp.send_text()   (24-hour window)

cron ──► POST /jobs/reminders → whatsapp.send_template("pengingat_angsuran")
```

| File | Purpose |
|---|---|
| `app/main.py` | FastAPI: `/webhook` (GET verify, POST receive), `/chat` (local test), `/jobs/reminders`, `/health` |
| `app/assistant.py` | System prompt, tool specs, agent loop, tool implementations, reminder text |
| `app/whatsapp.py` | Signature check, payload parsing, send text/template (demo mode without token) |
| `app/store.py` | SQLite schema, demo data, audit log |
| `app/rag.py` | BM25 retrieval with a small synonym list |
| `eval/run_eval.py` + `eval/cases.json` | Evaluation against the real LLM: required tools, keywords, forbidden content |
| `db/migrations/` + `app/migrate.py` + `docker-compose.yml` | PostgreSQL migrations and local database |
| `scripts/generate_dummy.py` | Dummy core banking export (CSV), including deliberately invalid rows |
| `scripts/import_core_banking.py` | Validate + upsert CSV into the database, report rejected rows |
| `tests/test_app.py` | 18 tests with a fake LLM (no API key needed); PostgreSQL tests (migrations, end-to-end) run when `TEST_DATABASE_URL` is set |

## Design decisions

- **No agent framework.** The tool-calling loop is ~30 lines, so it is easy to read, debug and audit.
- **Scoped tools.** The borrower is resolved from the WhatsApp number before the LLM runs, and tools only accept that borrower's ID. Prompt injection like "show me Pak Joko's bill" cannot reach other data.
- **Grounded policy answers.** Policy questions must go through retrieval; the model is told not to answer from memory.
- **Auditability.** Each incoming message, tool call, promise to pay and reminder is written to `audit_log`; account numbers are masked (`******5602`).
- **Webhook reliability.** Signature verified, 200 returned immediately, LLM work in a background task.
- **Provider-agnostic.** Any OpenAI-compatible endpoint via `LLM_BASE_URL` / `LLM_MODEL`.

## Database: PostgreSQL (or SQLite)

Customer data is **not hard-coded**. It is imported from CSV files that mimic a daily core banking export:

```
data/import/nasabah.csv   (cif, nama, no_hp)
data/import/pinjaman.csv  (no_rekening, cif, angsuran, jatuh_tempo, tunggakan, sisa_pokok)
        │
        ▼  scripts/import_core_banking.py
   normalize phone (08.. / +62.. → 62..) → validate → upsert (idempotent)
        │                                  └─► data/import/rejected.csv + audit_log
        ▼
   PostgreSQL (DATE, BIGINT, CHECK constraints, JSONB audit log, indexes)
```

## Migrations and idempotency

**Schema migrations** (`db/migrations/NNN_name.sql`, runner in `app/migrate.py`):
- Applied in order, each file once, inside a transaction (all-or-nothing).
- Recorded in `schema_migrations` with a SHA-256 checksum; editing an already-applied file is rejected, so schema changes always go into a new file.
- `pg_advisory_lock` prevents two app instances from migrating at the same time.
- Also runs automatically when the app starts. `python -m scripts.migrate --status` shows applied/pending.

**Idempotent operations:**
| Operation | How |
|---|---|
| Core banking import | Upsert on `cif` / `no_rekening` (`INSERT ... ON CONFLICT DO UPDATE`); re-running updates, never duplicates |
| WhatsApp webhook | Meta delivers webhooks at least once. Each `message_id` is claimed in `processed_messages` (primary key, `ON CONFLICT DO NOTHING`) before processing; retries are ignored, so the LLM is called and the reply sent only once. Status `received → done/failed` is kept for audit |
| Migrations | `CREATE ... IF NOT EXISTS` + version table; running `migrate` again is a no-op |

`app/store.py` runs the same queries on PostgreSQL (`DATABASE_URL`) or SQLite (unit tests / quick start).

## Run locally

```powershell
cd wa_collection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # fill in LLM_API_KEY

docker compose up -d db                    # PostgreSQL on localhost:15432
python -m scripts.migrate                  # apply database migrations
python -m scripts.generate_dummy           # create dummy CSV exports (30 customers + 4 bad rows)
python -m scripts.import_core_banking      # validate & import into PostgreSQL
uvicorn app.main:app --reload
```

Without Docker: leave `DATABASE_URL` empty in `.env` and the app uses SQLite with 3 demo customers.

Open http://127.0.0.1:8000/docs and try `POST /chat`:

```json
{"wa_id": "6281200000002", "text": "Tagihan saya berapa? Saya bisa bayar hari Jumat."}
```

Demo borrowers: `6281200000001` Ibu Rina (due in 3 days), `6281200000002` Bapak Joko (12 days late), `6281200000003` Ibu Dewi (40 days late).

```powershell
python -m pytest -q          # unit tests, no API key
python -m eval.run_eval      # evaluation with the real LLM
docker build -t wa-collection . && docker run -p 8010:8010 --env-file .env wa-collection
```

## Deploy to a VPS (GitHub Actions)

`.github/workflows/deploy.yml`: every push to `main` runs the tests (including the PostgreSQL tests). If they pass, it copies the code to the VPS over SSH (`git archive`) and runs `docker compose up -d --build`. The app listens on `127.0.0.1:8010`, so put a reverse proxy (Nginx/Caddy + HTTPS) in front of it for the WhatsApp webhook.

One-time setup on the VPS: install Docker + the compose plugin, add the deploy user to the `docker` group, and create `$VPS_APP_DIR/.env` from `.env.example` (`DATABASE_URL` is overridden by compose; optionally set `POSTGRES_PASSWORD`, but only before the first start).

Repository secrets: `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY` (private key; its public key goes in the VPS `~/.ssh/authorized_keys`), `VPS_APP_DIR` (e.g. `/opt/wa_collection`), and optionally `VPS_PORT` (default 22).

## What I would add for production

- Conversation history and rate limiting in Redis instead of memory
- Scheduled `pg_dump` backups with restore tests, and log/uptime monitoring
- Pull the core banking export automatically (SFTP), plus reconciliation against totals
- Hybrid retrieval (BM25 + embeddings) and a larger evaluation set run in CI on every prompt change
- PII masking before text is sent to the LLM, and data residency per bank requirements
- Human handover to a collection officer
