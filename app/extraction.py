import json
import logging
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

from dateutil import parser as date_parser

from app.config import Settings
from app.llm import LLMGateway, UsageTracker
from app.models import StoredJob
from app.parsers import ParsedDocument, SourceBlock, parse_document

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You extract facts from commercial real-estate documents.
Use only the supplied document evidence. Never infer a plausible value that is not supported.
Return valid JSON only. Every requested field must be present. Use null with an empty citation
when evidence is missing. Citations must be short verbatim evidence prefixed by the exact source
location shown in square brackets. Numbers must be JSON numbers without currency symbols or
separators. Dates must use YYYY-MM-DD. Percentages use the number printed, not a fraction.
Confidence is a number from 0 to 1."""


def extract_document(
    job: StoredJob,
    settings: Settings,
    update_stage: Callable[[str], None],
) -> tuple[dict[str, Any], bool]:
    started = time.monotonic()
    parsed = parse_document(Path(job.file_path))
    tracker = UsageTracker()
    gateway = LLMGateway(settings, tracker)
    partial = False

    if parsed.page_images:
        update_stage("READING_SCANS")
        partial = not _transcribe_scans(parsed, gateway, settings.primary_model) or partial

    update_stage("EXTRACTING")
    fields: dict[str, Any] = job.schema_data["fields"]
    primary = next(
        (key for key, definition in fields.items() if definition.get("primary") is True), None
    )
    evidence = parsed.text()
    if not evidence.strip():
        raise ValueError("document produced no readable evidence")

    if primary:
        raw_entries: list[dict[str, Any]] = []
        context = "\n".join(block.tagged_text() for block in parsed.blocks[:6])
        chunks = _table_chunks(parsed)
        for index, chunk in enumerate(chunks, start=1):
            update_stage(f"EXTRACTING_TABLE_{index}_OF_{len(chunks)}")
            chunk_evidence = (
                "GLOBAL DOCUMENT CONTEXT (for document-level fields only; do not create rows "
                f"from this section):\n{context}\n\nROW CHUNK (extract rows only from this section):\n{chunk}"
            )
            try:
                chunk_entries = _extract_batch(
                    gateway,
                    settings.primary_model,
                    job.schema_data,
                    fields,
                    chunk_evidence,
                    table_mode=True,
                )
            except Exception:
                logger.warning("table chunk %s failed; escalating", index, exc_info=True)
                try:
                    chunk_entries = _extract_batch(
                        gateway,
                        settings.strong_model,
                        job.schema_data,
                        fields,
                        chunk_evidence,
                        table_mode=True,
                    )
                except Exception:
                    logger.exception("table chunk %s failed after escalation", index)
                    chunk_entries = []
                    partial = True
            raw_entries.extend(chunk_entries)
        raw_entries = _deduplicate_entries(raw_entries, primary)
        if not raw_entries:
            raw_entries = [{}]
            partial = True
        entries = [_normalize_entry(entry, fields, parsed) for entry in raw_entries]
    else:
        merged: dict[str, Any] = {}
        for field_batch in _batches(fields, 14):
            try:
                batch_entries = _extract_batch(
                    gateway,
                    settings.primary_model,
                    job.schema_data,
                    field_batch,
                    evidence,
                    table_mode=False,
                )
            except Exception:
                logger.warning("field batch failed; escalating", exc_info=True)
                try:
                    batch_entries = _extract_batch(
                        gateway,
                        settings.strong_model,
                        job.schema_data,
                        field_batch,
                        evidence,
                        table_mode=False,
                    )
                except Exception:
                    logger.exception("field batch failed after escalation")
                    batch_entries = [{}]
                    partial = True
            if batch_entries:
                merged.update(batch_entries[0])
        entries = [_normalize_entry(merged, fields, parsed)]

    update_stage("VERIFYING")
    if not entries:
        entries = [_normalize_entry({}, fields, parsed)]
        partial = True
    metadata = tracker.metadata()
    metadata["latency_ms"] = int((time.monotonic() - started) * 1000)
    return {"entries": entries, "metadata": metadata}, partial


def _transcribe_scans(parsed: ParsedDocument, gateway: LLMGateway, model: str) -> bool:
    complete = True
    for start in range(0, len(parsed.page_images), 4):
        images = parsed.page_images[start : start + 4]
        page_list = [image.page_number for image in images]
        prompt = (
            "Transcribe the attached document pages faithfully, preserving headings, table rows, "
            f"columns, and values. Pages: {page_list}. Return "
            '{"pages":[{"page":1,"text":"complete transcription"}]}.'
        )
        try:
            response = gateway.json_completion(
                model=model,
                system_prompt="You are an accurate document OCR and table-transcription system.",
                user_prompt=prompt,
                images=images,
                max_tokens=12_000,
            )
            returned = response.get("pages", [])
            for page in returned if isinstance(returned, list) else []:
                if not isinstance(page, dict) or not isinstance(page.get("text"), str):
                    continue
                page_number = int(page.get("page", 0))
                if page_number in page_list and page["text"].strip():
                    parsed.blocks.append(
                        SourceBlock(f"Page {page_number}", page["text"].strip(), page_number)
                    )
        except Exception:
            logger.exception("scan transcription failed for pages %s", page_list)
            complete = False
    parsed.blocks.sort(key=lambda block: block.page_number or 0)
    return complete


def _extract_batch(
    gateway: LLMGateway,
    model: str,
    schema_data: dict[str, Any],
    fields: dict[str, Any],
    evidence: str,
    *,
    table_mode: bool,
) -> list[dict[str, Any]]:
    field_spec = {
        key: {
            "name": definition.get("name", key),
            "description": definition.get("description", ""),
            "primary": definition.get("primary", False),
        }
        for key, definition in fields.items()
    }
    row_instruction = (
        "This is a row-based schema. Return one entry for every detail row in the relevant table, "
        "excluding headers, subtotals, and totals unless the field descriptions explicitly request them."
        if table_mode
        else "This is a document-level extraction. Return exactly one entry."
    )
    prompt = f"""Schema name: {schema_data.get('name')}
Schema description: {schema_data.get('description', '')}
{row_instruction}

Fields:
{json.dumps(field_spec, indent=2)}

Return this shape:
{{"entries": [{{"field_key": {{"value": null, "citation": "", "confidence": 0.0}}}}]}}
Every returned entry must contain every field key listed above and no other field keys.

DOCUMENT EVIDENCE:
{evidence}
"""
    response = gateway.json_completion(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=prompt,
        max_tokens=16_000 if table_mode else 8_000,
    )
    entries = response.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("model did not return a non-empty entries list")
    return [entry for entry in entries if isinstance(entry, dict)]


def _normalize_entry(
    raw_entry: dict[str, Any], fields: dict[str, Any], parsed: ParsedDocument
) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, definition in fields.items():
        raw = raw_entry.get(key)
        if not isinstance(raw, dict):
            raw = {"value": raw, "citation": "", "confidence": 0.0}
        value = _normalize_value(raw.get("value"), key, definition)
        citation = raw.get("citation") if isinstance(raw.get("citation"), str) else ""
        try:
            confidence = float(raw.get("confidence", 0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        if value is None:
            citation = ""
        result: dict[str, Any] = {
            "value": value,
            "citation": citation.strip(),
            "confidence": confidence,
        }
        pages = _citation_pages(citation, parsed)
        if pages:
            result["page_numbers"] = pages
        locations = _citation_cells(citation, parsed.kind)
        if locations:
            result["source_locations"] = locations
        normalized[key] = result
    return normalized


def _normalize_value(value: Any, key: str, definition: dict[str, Any]) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, list):
        return [_normalize_value(item, key, definition) for item in value]
    if not isinstance(value, str):
        return str(value)
    stripped = value.strip()
    if not stripped or stripped.lower() in {"null", "none", "n/a", "not found", "unknown"}:
        return None
    description = f"{key} {definition.get('name', '')} {definition.get('description', '')}".lower()
    if "date" in description:
        try:
            parsed_date: date = date_parser.parse(stripped, fuzzy=False).date()
            return parsed_date.isoformat()
        except (ValueError, OverflowError):
            pass
    number = _plain_number(stripped)
    if number is not None:
        numeric_words = (
            "amount", "rent", "price", "cost", "income", "expense", "total", "balance",
            "deposit", "fee", "units", "count", "number", "area", "square", "sqft", "sf",
            "percent", "%", "rate", "year", "month", "value", "variance", "occupancy",
        )
        if any(word in description for word in numeric_words):
            return number
    return stripped


def _plain_number(value: str) -> int | float | None:
    text = value.strip().replace(",", "")
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1]
    text = re.sub(r"^[\$£€₹]\s*", "", text)
    text = re.sub(r"\s*%$", "", text)
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        return None
    number = float(text) if "." in text else int(text)
    return -number if negative else number


def _citation_pages(citation: str, parsed: ParsedDocument) -> list[int]:
    if parsed.kind != "pdf":
        return []
    pages = {int(value) for value in re.findall(r"\[Page\s+(\d+)\]", citation, re.I)}
    return sorted(pages)


def _citation_cells(citation: str, kind: str) -> list[str]:
    if kind not in {"xlsx", "csv"}:
        return []
    bracketed = re.findall(r"\[([^\]]+)]", citation)
    return [location for location in bracketed if re.search(r"(?:!|row\s+)\w*\d", location, re.I)]


def _batches(fields: dict[str, Any], size: int) -> list[dict[str, Any]]:
    items = list(fields.items())
    return [dict(items[index : index + size]) for index in range(0, len(items), size)]


def _table_chunks(parsed: ParsedDocument) -> list[str]:
    if parsed.kind == "pdf":
        groups = [[block] for block in parsed.blocks]
        max_groups, max_chars = 2, 35_000
    elif parsed.kind in {"xlsx", "csv"}:
        groups: list[list[SourceBlock]] = []
        for block in parsed.blocks:
            starts_row = bool(re.match(r"^A\d+=", block.text))
            if not groups or starts_row:
                groups.append([block])
            else:
                groups[-1].append(block)
        max_groups, max_chars = 18, 32_000
    else:
        groups = [[block] for block in parsed.blocks]
        max_groups, max_chars = 20, 32_000

    chunks: list[str] = []
    current: list[str] = []
    current_chars = 0
    for group in groups:
        group_text = "\n".join(block.tagged_text() for block in group)
        if current and (len(current) >= max_groups or current_chars + len(group_text) > max_chars):
            chunks.append("\n".join(current))
            current, current_chars = [], 0
        current.append(group_text)
        current_chars += len(group_text) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks or [parsed.text()]


def _deduplicate_entries(
    entries: list[dict[str, Any]], primary: str
) -> list[dict[str, Any]]:
    ordered: list[dict[str, Any]] = []
    positions: dict[str, int] = {}
    for entry in entries:
        field = entry.get(primary)
        value = field.get("value") if isinstance(field, dict) else field
        if value is None or str(value).strip() == "":
            continue
        identity = str(value).strip().casefold()
        if identity not in positions:
            positions[identity] = len(ordered)
            ordered.append(entry)
            continue
        existing = ordered[positions[identity]]
        for key, candidate in entry.items():
            if not isinstance(candidate, dict) or candidate.get("value") is None:
                continue
            current = existing.get(key)
            candidate_confidence = float(candidate.get("confidence") or 0)
            current_confidence = (
                float(current.get("confidence") or 0) if isinstance(current, dict) else -1
            )
            if not isinstance(current, dict) or current.get("value") is None or (
                candidate_confidence > current_confidence
            ):
                existing[key] = candidate
    return ordered

