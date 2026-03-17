from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import List

import arxiv

from config.settings import settings
from .metadata_extractor import PaperMetadata


def _default_query_terms() -> List[str]:
    return [
        "RAG",
        "\"retrieval augmented generation\"",
        "\"dense retrieval\"",
        "\"hybrid retrieval\"",
        "reranking",
        "\"RAG evaluation\"",
        "\"contextual retrieval\"",
    ]


def _build_search_query() -> str:
    categories = ["cs.IR", "cs.CL", "cs.LG"]
    cat_part = " OR ".join(f"cat:{c}" for c in categories)
    terms = _default_query_terms()
    term_part = " OR ".join(terms)
    return f"({cat_part}) AND ({term_part})"


def _date_range_last_24_months() -> tuple[datetime, datetime]:
    now = datetime.utcnow()
    start = now - timedelta(days=730)
    return start, now


def fetch_papers(max_results: int = 500) -> List[PaperMetadata]:
    """Fetch recent RAG-related papers from arxiv."""
    query = _build_search_query()
    start_date, end_date = _date_range_last_24_months()

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    papers: List[PaperMetadata] = []
    for result in search.results():
        if not (start_date <= result.published.replace(tzinfo=None) <= end_date):
            continue
        paper_id = result.get_short_id()
        pdf_url = result.pdf_url
        arxiv_url = f"https://arxiv.org/abs/{paper_id}"
        papers.append(
            PaperMetadata(
                paper_id=paper_id,
                title=result.title,
                authors=[a.name for a in result.authors],
                abstract=result.summary,
                published_date=result.published.date().isoformat(),
                pdf_url=pdf_url,
                arxiv_url=arxiv_url,
            )
        )
    return papers


def download_pdfs(papers: List[PaperMetadata], out_dir: Path | None = None) -> None:
    """Download PDFs for all papers into data/raw."""
    target_dir = out_dir or settings.data_raw_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    for paper in papers:
        pdf_path = target_dir / f"{paper.paper_id}.pdf"
        if pdf_path.exists():
            continue
        arxiv_client = arxiv.Client()
        # Re-fetch entry by id to leverage built-in download
        search = arxiv.Search(id_list=[paper.paper_id])
        for result in arxiv_client.results(search):
            result.download_pdf(dirpath=str(target_dir), filename=f"{paper.paper_id}.pdf")
            break

