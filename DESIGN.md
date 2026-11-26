# Design

## Approach

I chose a small Python/FastAPI service with a persistent SQLite WAL job store and a bounded thread pool. `POST /jobs` only validates and stores the upload before returning `202`; extraction happens in background workers. PENDING/RUNNING jobs are rescheduled after a restart, terminal states are immutable, and organization IDs scope reads. This keeps `docker compose up` to one service and one volume. More CPU/provider allowance is used by raising `MAX_WORKERS` and `MAX_LLM_CONCURRENCY`.

Parsing is deterministic before any model call. PyMuPDF extracts PDF text and renders pages with little text; `python-docx` preserves paragraphs and tables; `openpyxl` emits sheets, cells, cached values, and formula fallbacks; CSV parsing detects common delimiters and encodings. All parsers produce tagged evidence such as `[Page 4]` and `[Sheet!A12:Q12]`, which gives the model citation-ready context and enables `page_numbers`/`source_locations` in results.

The field list remains runtime input. No sample filename, schema, or answer is embedded in the service. A primary field makes a schema row-based. Spreadsheet rows are grouped into logical records, while PDF tables are grouped by page. Chunk size is inversely proportional to field count because every row repeats every field result; chunks run concurrently, are reassembled in source order, and are deduplicated by the primary value. Document schemas have fields batched in groups of 14. Values are normalized to JSON numbers, ISO dates, lists, or disciplined nulls, and every entry is completed with every schema key.

## Models and cost

- `z-ai/glm-5.3-flash` transcribes scanned page images. It was materially cheaper than using the general extraction model for vision.
- `google/gemini-3.8-flash` performs normal structured extraction.
- `openai/gpt-6.1-sol` is limited to descriptions that explicitly require calculation and to a failed primary batch.

All requests use only `LLM_BASE_URL` and `LLM_API_KEY`, with an allowlist containing exactly the models in the brief. Calls have timeouts, exponential backoff with jitter for 429/5xx/network failures, a global semaphore, and one local JSON-repair path. Failed multi-page OCR batches retry per page. Final sample artifacts report about $3.82 of model usage. Development used about $6.00 of the $10 key, including discarded tuning runs; $4.00 remained.

## What broke and what changed

The first rent-roll design used large serial chunks. It projected beyond the 30-minute limit and model output truncated at 195 of 325 rows. I stopped that run, bounded each chunk by expected field-result count, and ran independent chunks concurrently. The final output completed within the limit, returned 324 rows, and scored 0.992. The initial operating-statement prompt also omitted zero-activity and coded subtotal rows; the final rule returns every row carrying a real primary value, improving its score from 0.597 to 0.817.

One lease batch returned malformed JSON, so local repair was added before strong-model escalation. A vision response ended mid-string, which led to unterminated-JSON repair plus page-level retry. The final scanned-lease runs cost roughly $0.20 each. I intentionally kept unsupported or unclear values null: the final set has strong null discipline, although this leaves several misses in lease 003 and the offering memorandum.

The committed `outputs/*.json` include the validator-required top-level `schema` key. API results omit it and contain only `entries` and `metadata`, matching `output.schema.json`.

## Tradeoffs and another week

SQLite plus an in-process pool is reliable and simple for the required single Compose service, but it does not provide multi-host work claiming. With another week I would move the same worker contract to Redis/Postgres for horizontal replicas, add job leases and cancellation at 1,700 seconds, validate citations against exact source spans, and derive spreadsheet column/aggregation plans once per document to reduce the 65 calls used by the largest rent roll. I would also add a targeted verification pass for low-confidence calculated fields and build a larger held-out evaluation set before changing prompts further.

