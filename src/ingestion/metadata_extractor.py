from typing import List, Optional
from pydantic import BaseModel


class PaperMetadata(BaseModel):
    paper_id: str
    title: str
    authors: List[str]
    abstract: str
    published_date: str
    pdf_url: str
    arxiv_url: str


class ChunkMetadata(BaseModel):
    chunk_id: str
    paper_id: str
    section_heading: str
    position: int


class Chunk(BaseModel):
    id: str
    text: str
    paper: PaperMetadata
    section_heading: str
    position: int

