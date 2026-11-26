import base64
import csv
import io
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import openpyxl
import pymupdf as fitz
from docx import Document
from openpyxl.utils import get_column_letter


@dataclass(slots=True)
class SourceBlock:
    location: str
    text: str
    page_number: int | None = None

    def tagged_text(self) -> str:
        return f"[{self.location}] {self.text}"


@dataclass(slots=True)
class PageImage:
    page_number: int
    mime_type: str
    base64_data: str


@dataclass(slots=True)
class ParsedDocument:
    kind: str
    blocks: list[SourceBlock] = field(default_factory=list)
    page_images: list[PageImage] = field(default_factory=list)

    def text(self, max_chars: int = 240_000) -> str:
        pieces: list[str] = []
        used = 0
        for block in self.blocks:
            tagged = block.tagged_text()
            if used + len(tagged) + 1 > max_chars:
                remaining = max_chars - used
                if remaining > 0:
                    pieces.append(tagged[:remaining])
                break
            pieces.append(tagged)
            used += len(tagged) + 1
        return "\n".join(pieces)


def parse_document(path: Path) -> ParsedDocument:
    extension = path.suffix.lower()
    if extension == ".pdf":
        return _parse_pdf(path)
    if extension == ".docx":
        return _parse_docx(path)
    if extension == ".xlsx":
        return _parse_xlsx(path)
    if extension == ".csv":
        return _parse_csv(path)
    raise ValueError(f"unsupported document type: {extension}")


def _parse_pdf(path: Path) -> ParsedDocument:
    parsed = ParsedDocument(kind="pdf")
    with fitz.open(path) as document:
        if document.needs_pass:
            raise ValueError("password-protected PDF is not supported")
        for index, page in enumerate(document):
            page_number = index + 1
            text = page.get_text("text", sort=True).strip()
            if text:
                parsed.blocks.append(SourceBlock(f"Page {page_number}", text, page_number))
            if len(text) < 80:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
                image_bytes = pixmap.tobytes(output="jpeg", jpg_quality=78)
                parsed.page_images.append(
                    PageImage(
                        page_number=page_number,
                        mime_type="image/jpeg",
                        base64_data=base64.b64encode(image_bytes).decode("ascii"),
                    )
                )
    if not parsed.blocks and not parsed.page_images:
        raise ValueError("PDF contains no readable pages")
    return parsed


def _parse_docx(path: Path) -> ParsedDocument:
    document = Document(path)
    parsed = ParsedDocument(kind="docx")
    for index, paragraph in enumerate(document.paragraphs, start=1):
        text = paragraph.text.strip()
        if text:
            parsed.blocks.append(SourceBlock(f"Paragraph {index}", text))
    for table_index, table in enumerate(document.tables, start=1):
        for row_index, row in enumerate(table.rows, start=1):
            values = [cell.text.strip().replace("\n", " | ") for cell in row.cells]
            if any(values):
                parsed.blocks.append(
                    SourceBlock(
                        f"Table {table_index} row {row_index}",
                        "\t".join(values),
                    )
                )
    if not parsed.blocks:
        raise ValueError("DOCX contains no readable text or tables")
    return parsed


def _parse_xlsx(path: Path) -> ParsedDocument:
    values_book = openpyxl.load_workbook(path, data_only=True, read_only=True)
    formulas_book = openpyxl.load_workbook(path, data_only=False, read_only=True)
    parsed = ParsedDocument(kind="xlsx")
    try:
        for sheet_name in values_book.sheetnames:
            values_sheet = values_book[sheet_name]
            formulas_sheet = formulas_book[sheet_name]
            for row_number, (value_row, formula_row) in enumerate(
                zip(values_sheet.iter_rows(), formulas_sheet.iter_rows()), start=1
            ):
                cells: list[str] = []
                first_column = None
                last_column = None
                for column_number, (value_cell, formula_cell) in enumerate(
                    zip(value_row, formula_row), start=1
                ):
                    value = value_cell.value
                    if value is None and isinstance(formula_cell.value, str):
                        value = formula_cell.value
                    if value is None:
                        continue
                    first_column = first_column or column_number
                    last_column = column_number
                    coordinate = f"{get_column_letter(column_number)}{row_number}"
                    cells.append(f"{coordinate}={_display_value(value)}")
                if cells:
                    start = get_column_letter(first_column or 1)
                    end = get_column_letter(last_column or first_column or 1)
                    parsed.blocks.append(
                        SourceBlock(
                            f"{sheet_name}!{start}{row_number}:{end}{row_number}",
                            " | ".join(cells),
                        )
                    )
    finally:
        values_book.close()
        formulas_book.close()
    if not parsed.blocks:
        raise ValueError("XLSX contains no readable cells")
    return parsed


def _parse_csv(path: Path) -> ParsedDocument:
    raw = path.read_bytes()
    text = _decode_text(raw)
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    parsed = ParsedDocument(kind="csv")
    for row_number, row in enumerate(rows, start=1):
        cells = [
            f"{get_column_letter(column)}{row_number}={value.strip()}"
            for column, value in enumerate(row, start=1)
            if value.strip()
        ]
        if cells:
            parsed.blocks.append(
                SourceBlock(f"CSV row {row_number}", " | ".join(cells))
            )
    if not parsed.blocks:
        raise ValueError("CSV contains no readable rows")
    return parsed


def _decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _display_value(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    return str(value).replace("\n", " | ")

