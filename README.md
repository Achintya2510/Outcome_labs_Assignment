# Outcome Document Extraction Service

Schema-driven extraction for PDF, DOCX, XLSX, and CSV documents. The service accepts jobs asynchronously, persists their state, and returns normalized values with source citations, confidence scores, and model-usage metadata.

## Run

Create a local environment file and set the supplied key:

```bash
cp .env.example .env
# Edit .env and set LLM_API_KEY. LLM_BASE_URL may be changed by the evaluator.
docker compose up --build
```

The API listens on `http://localhost:8080`. No host Python installation is required.

```bash
curl http://localhost:8080/health

curl -X POST http://localhost:8080/jobs \
  -F "file=@document.pdf" \
  -F "schema=$(cat field_schema.json)"

curl http://localhost:8080/jobs/<job_id>
```

`POST /jobs` accepts the optional `X-Organization-Id` header and `webhook_url` form field. A job created with an organization ID is only readable using the same ID.

Configuration is through environment variables only:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL` | required | OpenAI-compatible gateway |
| `LLM_API_KEY` | required | Gateway bearer token |
| `PRIMARY_MODEL` | `google/gemini-3.8-flash` | Structured extraction |
| `SCAN_MODEL` | `z-ai/glm-5.3-flash` | Scanned-page transcription |
| `STRONG_MODEL` | `openai/gpt-6.1-sol` | Computed fields and failed batches |
| `MAX_WORKERS` | `4` | Concurrent document workers |
| `MAX_LLM_CONCURRENCY` | `4` | Process-wide provider concurrency |
| `JOB_TIMEOUT_SECONDS` | `1700` | Reserved job deadline |

## Tests

```bash
python -m unittest discover -s tests -v
```

The service tests cover health, asynchronous submission, terminal completion, tenant isolation, bad inputs, and immutable terminal states.

## Sample results

All eight artifacts in `outputs/` print `VALID` with the supplied validator.

| Document | Entries | Score |
|---|---:|---:|
| `boxscore_001` | 10 | 1.000 |
| `budget_001` | 55 | 0.999 |
| `lease_001` | 1 | 0.850 |
| `lease_002` | 1 | 0.825 |
| `lease_003` | 1 | 0.725 |
| `om_001` | 1 | 0.828 |
| `rentroll_001` | 324 | 0.992 |
| `t12_001` | 105 | 0.817 |
| **Mean** |  | **0.879** |

Reproduce the validation from a checkout placed beside the supplied assignment package:

```bash
python ../Outcome_Take_Home_Assignment_IITB/tools/validate.py outputs/ \
  --schema-dir ../Outcome_Take_Home_Assignment_IITB/sample/schemas \
  --truth-dir ../Outcome_Take_Home_Assignment_IITB/sample/sample-data-output-validated
```

`tools/run_sample.py` regenerates one output without placing supplied documents or answers in this repository.

## Architecture summary

FastAPI writes uploads and job state to a persistent Docker volume, returns `202` immediately, and schedules work in a configurable worker pool. Parsers preserve page, paragraph, sheet, cell, and CSV-row locations. Scanned PDF pages are transcribed with the permitted vision model. Table rows are split into output-safe chunks and processed concurrently; non-table fields are batched. Results are normalized and all requested keys are emitted, with null used when evidence is absent. SQLite WAL state is recovered on restart, provider calls use bounded concurrency and exponential retry, and terminal states cannot change.

See [DESIGN.md](DESIGN.md) for decisions and tradeoffs.

