from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pdfplumber
from pydantic import BaseModel

from config.settings import settings
from .metadata_extractor import Chunk, PaperMetadata


class ParsedChunk(BaseModel):
    chunk: Chunk


def _iter_section_chunks(text: str, paper: PaperMetadata) -> Iterable[Chunk]:
    """Very simple section splitter based on heading-like lines.

    This is intentionally heuristic; can be refined later.
    """
    lines = text.splitlines()
    sections: List[tuple[str, List[str]]] = []
    current_heading = "Unknown Section"
    current_body: List[str] = []

    def flush_section():
        nonlocal current_heading, current_body
        if current_body:
            sections.append((current_heading, current_body))
            current_body = []

    for line in lines:
        stripped = line.strip()
        if stripped and (
            stripped.isupper()
            or stripped.startswith(("1 ", "2 ", "3 ", "4 ", "5 "))
            or stripped.lower().startswith(("introduction", "conclusion", "abstract"))
        ):
            flush_section()
            current_heading = stripped
        else:
            current_body.append(line)
    flush_section()

    if not sections:
        # Fallback: single section
        sections = [("Body", lines)]

    for idx, (heading, body_lines) in enumerate(sections):
        text_block = "\n".join([heading] + body_lines).strip()
        if not text_block:
            continue
        chunk_id = f"{paper.paper_id}-sec-{idx}"
        yield Chunk(
            id=chunk_id,
            text=text_block,
            paper=paper,
            section_heading=heading,
            position=idx,
        )


def parse_pdf_to_chunks(pdf_path: Path, paper: PaperMetadata) -> List[Chunk]:
    with pdfplumber.open(pdf_path) as pdf:
        texts = [page.extract_text() or "" for page in pdf.pages]
    full_text = "\n".join(texts)
    return list(_iter_section_chunks(full_text, paper))


def parse_all_pdfs(papers: List[PaperMetadata]) -> List[Chunk]:
    raw_dir = settings.data_raw_dir
    all_chunks: List[Chunk] = []
    for paper in papers:
        pdf_path = raw_dir / f"{paper.paper_id}.pdf"
        if not pdf_path.exists():
            continue
        chunks = parse_pdf_to_chunks(pdf_path, paper)
        all_chunks.extend(chunks)
    return all_chunks

