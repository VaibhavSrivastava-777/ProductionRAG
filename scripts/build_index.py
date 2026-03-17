from __future__ import annotations

import argparse
import json
from pathlib import Path

from config.settings import settings
from src.ingestion.arxiv_fetcher import fetch_papers, download_pdfs
from src.ingestion.metadata_extractor import PaperMetadata, Chunk
from src.ingestion.pdf_parser import parse_all_pdfs


def run_ingestion(skip_download: bool = False, skip_parse: bool = False) -> None:
    data_processed = settings.data_processed_dir
    data_processed.mkdir(parents=True, exist_ok=True)

    metadata_path = data_processed / "papers_metadata.json"
    chunks_path = data_processed / "chunks.jsonl"

    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            papers_data = json.load(f)
        papers = [PaperMetadata(**p) for p in papers_data]
    else:
        papers = fetch_papers()
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump([p.model_dump() for p in papers], f, ensure_ascii=False, indent=2)

    if not skip_download:
        download_pdfs(papers)

    if not skip_parse:
        chunks = parse_all_pdfs(papers)
        with chunks_path.open("w", encoding="utf-8") as f:
            for ch in chunks:
                f.write(json.dumps(ch.model_dump(), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest arxiv papers and build chunk corpus.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading PDFs")
    parser.add_argument("--skip-parse", action="store_true", help="Skip parsing PDFs into chunks")
    args = parser.parse_args()

    run_ingestion(skip_download=args.skip_download, skip_parse=args.skip_parse)


if __name__ == "__main__":
    main()

