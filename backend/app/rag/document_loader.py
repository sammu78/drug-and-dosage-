"""Phase 8: Approved research document loader and chunk splitter."""
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings


def load_approved_documents() -> List[Document]:
    """Load approved markdown research files and verified inspection/preprocessing reports."""
    candidate_paths: List[Path] = []
    if settings.RESEARCH_DIR.exists():
        candidate_paths.extend(sorted(settings.RESEARCH_DIR.glob("*.md")))
    for report_name in ("dataset_inspection_report.md", "preprocessing_report.md"):
        rp = settings.REPORTS_DIR / report_name
        if rp.exists():
            candidate_paths.append(rp)

    docs: List[Document] = []
    for path in candidate_paths:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "category": "research_doc" if path.parent == settings.RESEARCH_DIR else "verified_report",
                },
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    return splitter.split_documents(docs)
