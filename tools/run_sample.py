"""Run one supplied sample through the extraction pipeline and save its output."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings
from app.extraction import extract_document
from app.models import JobState, StoredJob


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("document", type=Path)
    parser.add_argument("schema", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    schema_data = json.loads(args.schema.read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    job = StoredJob(
        job_id=f"sample-{args.document.stem}",
        status=JobState.RUNNING,
        created_at=now,
        updated_at=now,
        file_path=str(args.document.resolve()),
        filename=args.document.name,
        schema_data=schema_data,
    )
    result, partial = extract_document(
        job,
        get_settings(),
        lambda stage: print(f"stage: {stage}", flush=True),
    )
    output = {"schema": schema_data["name"], **result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        f"wrote {args.output} ({len(result['entries'])} entries, partial={partial}, "
        f"calls={result['metadata']['model_calls']}, cost=${result['metadata']['cost_usd']:.6f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
