"""
cv_embedder.py — Module 1: CV Knowledge Base Setup

WHY CHANGED from Gemini → sentence-transformers:
  Groq has NO embeddings API. We use the free, offline HuggingFace model
  'all-MiniLM-L6-v2' (384-dim vectors) via sentence-transformers instead.
  It runs on CPU, needs no API key, and is fast enough for a one-time
  ingestion of ~20-50 CV chunks.

Run once before the daily pipeline:
    python src/cv_embedder.py

Re-run whenever your CV or preference profile changes.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import NamedTuple

import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).parent))
from config import CV_DATA_DIR, CHROMA_DIR, get_settings
from logger import get_logger, log_tool_call

log      = get_logger("cv_embedder")
settings = get_settings()


# ── Data structures ───────────────────────────────────────────────

class Chunk(NamedTuple):
    chunk_id:   str
    text:       str
    source:     str    # "cv" | "preference_profile"
    section:    str    # e.g. "Skills", "Experience"
    char_count: int


# ── Text extraction ───────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: Path) -> str:
    log.info(f"Extracting PDF: {pdf_path.name}")
    reader = PdfReader(str(pdf_path))
    pages  = [page.extract_text() or "" for page in reader.pages]
    text   = "\n\n".join(p for p in pages if p.strip())
    log.info(f"Extracted {len(text)} chars from {len(reader.pages)} pages")
    return text


def extract_text_from_file(path: Path) -> str:
    return extract_text_from_pdf(path) if path.suffix.lower() == ".pdf" \
           else path.read_text(encoding="utf-8")


# ── Chunking ──────────────────────────────────────────────────────

_SECTION_RE = re.compile(
    r"\n\s*(?:EDUCATION|EXPERIENCE|WORK HISTORY|SKILLS|TECHNICAL SKILLS|"
    r"PROJECTS|CERTIFICATIONS?|ACHIEVEMENTS?|PUBLICATIONS?|SUMMARY|PROFILE|"
    r"OBJECTIVE|CONTACT|LANGUAGES|HOBBIES)[^\n]*\n",
    re.IGNORECASE,
)


def chunk_cv(cv_text: str) -> list[Chunk]:
    splits = _SECTION_RE.split(cv_text)
    headers = _SECTION_RE.findall(cv_text)
    chunks: list[Chunk] = []

    if len(splits) > 1:
        log.info(f"CV section detection: {len(headers)} sections found")
        # Preamble (contact info etc.)
        if splits[0].strip():
            chunks += [_make_chunk(splits[0], "cv", "Header/Contact", 0)]
        for i, header in enumerate(headers):
            content = splits[i + 1].strip() if i + 1 < len(splits) else ""
            if content:
                for j, window in enumerate(_slide(content)):
                    chunks.append(_make_chunk(window, "cv", header.strip(), len(chunks)))
    else:
        log.warning("No sections detected — sliding-window chunking")
        for i, window in enumerate(_slide(cv_text)):
            chunks.append(_make_chunk(window, "cv", f"Chunk_{i}", i))

    log.info(f"CV chunking complete: {len(chunks)} chunks")
    return chunks


def chunk_preference_profile(text: str) -> list[Chunk]:
    sections = re.split(r"\n={30,}\n", text)
    chunks   = []
    for i, sec in enumerate(sections):
        sec = sec.strip()
        if not sec:
            continue
        label = sec.split("\n")[0].strip()
        chunks.append(_make_chunk(sec, "preference_profile", label, i))
    log.info(f"Preference profile: {len(chunks)} chunks")
    return chunks


def _slide(text: str, window: int = 800, overlap: int = 100) -> list[str]:
    if len(text) <= window:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + window, len(text))
        out.append(text[start:end])
        if end == len(text):
            break
        start += window - overlap
    return out


def _make_chunk(text: str, source: str, section: str, idx: int) -> Chunk:
    cid = hashlib.sha256(f"{source}:{section}:{idx}:{text[:100]}".encode()).hexdigest()[:16]
    return Chunk(cid, text.strip(), source, section, len(text))


# ── Embedding (sentence-transformers — local, no API key) ─────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    WHY sentence-transformers:
      Groq does not offer an embeddings endpoint. sentence-transformers
      runs the 'all-MiniLM-L6-v2' model locally on CPU. It produces
      384-dimensional vectors in milliseconds per chunk.
    """
    log_tool_call(log, "sentence_transformers_encode",
                  {"model": settings.embedding_model, "count": len(texts)})
    model      = SentenceTransformer(settings.embedding_model)
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    log.info(f"Encoded {len(texts)} chunks → {embeddings.shape[1]}-dim vectors")
    return embeddings.tolist()


# ── ChromaDB persistence ──────────────────────────────────────────

def store_in_chromadb(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    client     = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=settings.chroma_cv_collection,
        metadata={"hnsw:space": "cosine"},
    )
    log_tool_call(log, "chromadb_upsert",
                  {"collection": settings.chroma_cv_collection, "count": len(chunks)})
    collection.upsert(
        ids       =[c.chunk_id  for c in chunks],
        embeddings=embeddings,
        documents =[c.text      for c in chunks],
        metadatas =[{"source": c.source, "section": c.section,
                     "char_count": c.char_count} for c in chunks],
    )
    log.info(f"ChromaDB: {collection.count()} total docs in '{settings.chroma_cv_collection}'")


# ── Main entry point ──────────────────────────────────────────────

def run_embedder(cv_filename: str | None = None) -> None:
    log.info("=" * 60)
    log.info("PersonaJob AI — CV Embedder (Module 1, Groq edition)")
    log.info("=" * 60)

    # Find CV
    if cv_filename:
        cv_path = CV_DATA_DIR / cv_filename
    else:
        candidates = [f for f in (list(CV_DATA_DIR.glob("*.pdf")) +
                                   list(CV_DATA_DIR.glob("*.txt")))
                      if "preference_profile" not in f.name]
        if not candidates:
            log.error(f"No CV in {CV_DATA_DIR}. Add prasad_cv.pdf and re-run.")
            return
        cv_path = candidates[0]
        log.info(f"Auto-detected CV: {cv_path.name}")

    all_chunks: list[Chunk] = []
    all_chunks += chunk_cv(extract_text_from_file(cv_path))

    profile_path = CV_DATA_DIR / "preference_profile.txt"
    if profile_path.exists():
        all_chunks += chunk_preference_profile(
            profile_path.read_text(encoding="utf-8")
        )
    else:
        log.warning("preference_profile.txt missing — skipped")

    log.info(f"Total chunks to embed: {len(all_chunks)}")
    embeddings = embed_texts([c.text for c in all_chunks])
    store_in_chromadb(all_chunks, embeddings)

    log.info("Done! ChromaDB is ready.")
    log.info("Next step: python src/main.py --dry-run --skip-fetch")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="PersonaJob AI — CV Embedder")
    p.add_argument("--cv", default=None, help="CV filename inside cv_data/")
    run_embedder(cv_filename=p.parse_args().cv)
