# WA Collection Assistant (FastAPI + LLM)

Sample project: WhatsApp collection assistant for a BPR, built with FastAPI and an LLM with tool calling. Built as a learning/demo project — all customer data is fictional.

## What it does

A borrower chats on WhatsApp. The assistant:
- checks **their own** loan: installment, due date, days past due, penalty (`cek_tagihan`),
- records a **promise to pay** within 7 days (`catat_janji_bayar`),
- answers policy / service / procedure questions from the BPR's documents with RAG and cites the source (`cari_kebijakan`),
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
           │    └─ cari_kebijakan     → RAG: hybrid retrieval over data/docs/*.md → cited chunks
           └─ every step → audit_log (account numbers masked)
                 ▼
         whatsapp.send_text()   (24-hour window)

cron ──► POST /jobs/reminders → whatsapp.send_template("pengingat_angsuran")
```

| File | Purpose |
|---|---|
| `app/main.py` | FastAPI: `/webhook` (GET verify, POST receive), `/chat` (local test), `/rag/search` (retrieval debug, no LLM), `/jobs/reminders`, `/health` |
| `app/assistant.py` | System prompt, tool specs, agent loop, tool implementations, reminder text |
| `app/whatsapp.py` | Signature check, payload parsing, send text/template (demo mode without token) |
| `app/waha.py` | Second channel for internal testing: WAHA (self-hosted WhatsApp HTTP API) webhook HMAC check, parsing, `@lid` sender lookup, send text |
| `scripts/add_tester.py` | Map a tester WhatsApp number to a demo customer |
| `app/store.py` | SQLite schema, demo data, audit log |
| `app/rag.py` | RAG: chunking, keyword + optional vector retrieval (pgvector), RRF fusion, citations, PostgreSQL ingestion |
| `data/docs/*.md` | Knowledge base: collection policy, customer FAQ, field collection SOP (fictional) |
| `scripts/ingest_docs.py` | Sync documents into PostgreSQL `doc_chunks` (idempotent, re-embeds only changed chunks) |
| `eval/eval_retrieval.py` + `eval/retrieval_cases.json` | Retrieval evaluation without an LLM: hit@1, hit@3, MRR |
| `eval/run_eval.py` + `eval/cases.json` | Evaluation against the real LLM: required tools, keywords, forbidden content |
| `db/migrations/` + `app/migrate.py` + `docker-compose.yml` | PostgreSQL migrations and local database |
| `scripts/generate_dummy.py` | Dummy core banking export (CSV), including deliberately invalid rows |
| `scripts/import_core_banking.py` | Validate + upsert CSV into the database, report rejected rows |
| `tests/test_app.py` | 29 tests with a fake LLM and fake embedder (no API key needed); PostgreSQL tests (migrations, end-to-end, RAG ingestion, pgvector) run when `TEST_DATABASE_URL` is set; pgvector tests skip when the `vector` extension is not available |

## Design decisions

- **No agent framework.** The tool-calling loop is ~30 lines, so it is easy to read, debug and audit.
- **Scoped tools.** The borrower is resolved from the WhatsApp number before the LLM runs, and tools only accept that borrower's ID. Prompt injection like "show me Pak Joko's bill" cannot reach other data.
- **Grounded answers with sources.** Policy questions must go through retrieval, answers end with the cited document section, and if nothing relevant is found the assistant says so and refers to customer service instead of answering from memory.
- **Auditability.** Each incoming message, tool call, promise to pay and reminder is written to `audit_log`; account numbers are masked (`******5602`).
- **Webhook reliability.** Signature verified, 200 returned immediately, LLM work in a background task.
- **Provider-agnostic.** Any OpenAI-compatible endpoint via `LLM_BASE_URL` / `LLM_MODEL`.

## RAG (retrieval-augmented generation)

```
data/docs/*.md ──chunk per section (## ...)──► chunks (id, document, section, text, hash)
        │
        ▼  python -m scripts.ingest_docs   (PostgreSQL, idempotent)
   doc_chunks: search_text → tsvector (GIN index) · embedding_vec vector(384) (HNSW index) · content_hash
        │
        ▼  cari_kebijakan(question)
   keyword search (PostgreSQL full-text / BM25)       ─┐
   vector search (pgvector: ORDER BY embedding_vec <=> q) ┼─► Reciprocal Rank Fusion ─► top 3 chunks + citation
                                                 │
   nothing relevant → "TIDAK DITEMUKAN" → assistant refers to customer service (no made-up answer)
```

- **Hybrid retrieval.** Keyword search catches exact terms (OTP, BPKB, virtual account); vector search catches paraphrases ("wafat" → asuransi kredit). Results are merged with RRF, so the two score scales never need to be compared.
- **Vector database: pgvector.** The `db` service runs `pgvector/pgvector:pg16` (still PostgreSQL 16, so an existing data volume keeps working). Migration `004_pgvector` enables the `vector` extension, adds `doc_chunks.embedding_vec vector(384)` with an **HNSW** index (`vector_cosine_ops`), and copies existing 384-dimension embeddings into it. The nearest-neighbour search runs in SQL (`ORDER BY embedding_vec <=> query LIMIT 20`, similarity = `1 - distance`, filtered by a minimum similarity), so vectors are never loaded into the app.
- **Embeddings are optional** (`EMBEDDING_PROVIDER`): `none` (keyword only, default), `fastembed` (free local multilingual model, 384 dimensions), or `openai` (any OpenAI-compatible `/embeddings` endpoint). DeepSeek has no embedding API, so local embeddings keep the stack free.
- **Enabling vector search:**
  ```powershell
  pip install fastembed                     # ~220 MB model, downloaded once
  # .env: EMBEDDING_PROVIDER=fastembed
  python -m scripts.migrate                 # applies 004_pgvector
  python -m scripts.ingest_docs             # fills embedding_vec (only chunks that changed or have no vector yet)
  ```
  The column has a fixed size (384). A model with another dimension fails with a clear error instead of storing wrong vectors; using it needs a new migration (new `vector(n)` column + index) and `VECTOR_DIM` in `app/rag.py`.
- **Fallback.** Without the `vector` extension (plain `postgres:16`), `004_pgvector` only logs a NOTICE, and vector search falls back to the `REAL[]` column with cosine in Python (a warning is logged). The `REAL[]` column is kept and still filled for that reason. SQLite (no `DATABASE_URL`) keeps using the in-memory retriever.
- **Citations and audit.** Each chunk carries `document › section`; the assistant ends policy answers with the source, and every retrieval (question, chunk ids, keyword/vector ranks) is written to `audit_log`.
- **Idempotent ingestion.** `content_hash` per chunk: unchanged chunks are skipped (no repeated embedding cost), edited chunks are updated, chunks from deleted documents are removed.
- **Measured.** `python -m eval.eval_retrieval` reports hit@1 / hit@3 / MRR on 15 realistic questions (keyword only: hit@3 1.0, MRR 0.92); a test fails if hit@3 drops below 0.9.

Try retrieval without an LLM: `GET /rag/search?q=kantor buka hari sabtu`.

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

## Error handling and logging

**Errors** (`app/errors.py`): library exceptions are caught where they happen and re-raised as one of three app errors, with the original kept as the cause (`raise ... from e`):

| Error | Raised by | HTTP |
|---|---|---|
| `DatabaseError` | `Store` (any `sqlite3` / `psycopg` error, failed migration) | 503 |
| `JsonDataError` | `app/jsonio.py` (broken webhook body, broken/missing JSON file, wrong root type) | 400 |
| `ExternalServiceError` | LLM, WhatsApp Cloud API, WAHA, embedding API | 502 |

Every error response has the same shape: `{"error", "message", "request_id"}`. 5xx responses never include internal details (SQL, hosts). Other rules:
- SQLite transactions roll back on error; psycopg rolls back on its own. Log lines include the SQL but never its parameter values.
- `audit()` never breaks the customer flow. If the INSERT fails, the full audit record goes to `error.log` (`AUDIT_FALLBACK`).
- Tools fail closed: when a tool raises an error, the LLM never gets a partial result. The customer gets the "gangguan" message and the message is marked `failed`.
- `/jobs/reminders`: one failed send does not stop the batch. Failures are returned in `errors` and audited as `reminder_failed`.
- `/health` also checks the database (503 when it is down).
- JSON files are written atomically (`jsonio.write_file`).

**Logs** (`app/logging_setup.py`), in `LOG_DIR` (default `logs/`, a Docker volume `applogs`). Each file holds one JSON object per line and rotates daily, kept for `LOG_RETENTION_DAYS` days:

| File | Content |
|---|---|
| `app.log` | everything (access log, DB, LLM, channels) |
| `error.log` | ERROR and above |
| `activity.log` | business activity: `webhook_received`, `message_in`, `llm_call` (ms, tools, tokens), `tool_call`, `wa_send`, `message_done/failed`, `audit:*`, `reminder_job_*` |

**`error_log` table** (migration `005_error_log.sql`, `app/error_sink.py`): every ERROR/CRITICAL line is also copied to the database with `request_id`, `error_type`, `stack_trace`, and `context` (JSONB). The copy runs in a background thread, so a slow or down database never slows requests. When the database itself is down, those errors stay only in `error.log`. Rows older than `ERROR_LOG_RETENTION_DAYS` (90) are deleted at startup. Turn it off with `ERROR_LOG_DB=off`.

```
python -m scripts.read_logs --db                       # latest errors from the table
python -m scripts.read_logs --db --request-id <id> --detail
python -m scripts.simulate_errors --simpan-ke-db       # 10 simulated errors into error_log (safe, demo data)
```

Every line carries a `request_id` (from the `X-Request-ID` header, or generated). It is also returned in the response, so you can follow one message across log files: `grep <request_id> logs/app.log`. Phone numbers are masked (`***7890`), and message text is never logged. Set `LOG_LEVEL=DEBUG` to log every query with its duration. Queries slower than `DB_SLOW_QUERY_MS` are logged as warnings.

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
python -m scripts.ingest_docs              # load data/docs into doc_chunks for RAG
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
python -m eval.eval_retrieval   # retrieval quality (hit@k, MRR), no LLM
python -m eval.run_eval      # evaluation with the real LLM
docker build -t wa-collection . && docker run -p 8010:8010 --env-file .env wa-collection
```

## Deploy to a VPS (GitHub Actions)

`.github/workflows/deploy.yml`: every push to `main` runs the tests (including the PostgreSQL tests). If they pass, it copies the code to the VPS over SSH (`git archive`) and runs `docker compose up -d --build`. The app listens on `127.0.0.1:8010`, so put a reverse proxy (Nginx/Caddy + HTTPS) in front of it for the WhatsApp webhook.

One-time setup on the VPS: install Docker + the compose plugin, add the deploy user to the `docker` group, and create `$VPS_APP_DIR/.env` from `.env.example` (`DATABASE_URL` is overridden by compose; optionally set `POSTGRES_PASSWORD`, but only before the first start).

Vector search in production: the app image installs fastembed and downloads the embedding model at build time (`EMBEDDINGS` build arg, default `fastembed`; about +300 MB image size, and the model needs roughly 300–500 MB of RAM). Set `EMBEDDING_PROVIDER=fastembed` in the VPS `.env`. The deploy then runs `scripts.ingest_docs`, which fills `embedding_vec`, and restarts the app. Set `EMBEDDINGS=none` in the VPS `.env` for a smaller image with keyword search only.

Repository secrets: `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY` (private key; its public key goes in the VPS `~/.ssh/authorized_keys`), `VPS_APP_DIR` (e.g. `/opt/wa_collection`), and optionally `VPS_PORT` (default 22).

## What I would add for production

- Conversation history and rate limiting in Redis instead of memory
- Scheduled `pg_dump` backups with restore tests, and log/uptime monitoring
- Pull the core banking export automatically (SFTP), plus reconciliation against totals
- a reranker for larger document sets, document versioning, and a larger evaluation set reviewed with the business team
- PII masking before text is sent to the LLM, and data residency per bank requirements
- Human handover to a collection officer

## WhatsApp via WAHA (internal testing)

The production channel for a bank is the official **WhatsApp Business Cloud API** (`POST /webhook`). For internal testing with a real phone, the same assistant also runs behind a self-hosted [WAHA](https://waha.devlike.pro/) instance (WhatsApp HTTP API), which is logged in to a dedicated test number. WAHA is not an official Meta product, so it is used only for testing.

```
phone ──WA──► WAHA (waha.atoai.id) ──POST https://wa.atoai.id/waha/webhook (HMAC-SHA512)──► app
                                                         same assistant, tools, dedup, audit_log
app ──POST https://waha.atoai.id/api/sendText (X-Api-Key)──► WAHA ──WA──► phone
```

- The channel is pluggable: `/webhook` (Cloud API) and `/waha/webhook` (WAHA) only differ in how messages are verified, parsed and sent. Scoped tools, RAG, `processed_messages` dedup and `audit_log` are shared.
- Webhooks are verified with `X-Webhook-Hmac` (HMAC-SHA512, `WAHA_WEBHOOK_SECRET`); group chats, status updates, media and the bot's own messages are ignored.
- Senders shown as a hidden `@lid` ID are mapped to a phone number through WAHA (`/api/{session}/lids/{lid}`); if that fails, the message is logged as `waha_unresolved_sender` and skipped (or, with `GUEST_MODE=on`, answered as a guest).
- Nginx (`deploy/nginx/wa.atoai.id.conf`) exposes only `/waha/webhook`, `/webhook` and `/health`; `/chat`, `/rag/search` and `/jobs/reminders` have no authentication and stay on `127.0.0.1:8010`.
- Testers must be known customers: `python -m scripts.add_tester 6281234567890 --cif CIF0001` maps a tester's WhatsApp number to a demo customer (logged in `audit_log`).
- **Guest mode** (`GUEST_MODE=on`, default off): unknown numbers may ask policy/FAQ questions. They get a separate system prompt and **only** the `cari_kebijakan` (RAG) tool. Any other tool call is rejected in code, so there is no access to bills or promises to pay. They are limited to `GUEST_DAILY_LIMIT` messages per number per 24 hours (default 10), counted from `audit_log`, so the limit survives restarts. Over the limit, the reply is a fixed text and the LLM is not called. With guest mode off, unknown numbers are rejected without an LLM call, as before.
