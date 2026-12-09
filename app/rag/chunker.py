import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    """Single semantic chunk extracted from schema DDL, JPA entity docs, or optimization rules."""

    doc_id: str
    source_file: str
    section: str
    doc_type: str
    content: str


_SQL_TABLE_RE = re.compile(r"CREATE\s+TABLE\s+([a-zA-Z0-9_]+)", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)


def _infer_doc_type(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    if "schemas" in parts or path.suffix == ".sql":
        return "schema"
    if "jpa" in parts:
        return "jpa_entity"
    if "rules" in parts:
        return "optimization_rule"
    return "documentation"


def _make_doc_id(source_file: str, section: str, index: int) -> str:
    digest = hashlib.sha1(f"{source_file}:{section}:{index}".encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", section.lower()).strip("-")[:32] or "chunk"
    return f"{slug}-{digest}"


def _split_sql_blocks(text: str) -> list[tuple[str, str]]:
    """Group DDL statements by table + associated CREATE INDEX statements."""
    blocks: list[tuple[str, str]] = []
    # Split on CREATE TABLE boundaries while keeping trailing CREATE INDEX statements with the table
    lines = text.splitlines()
    current_section = "Schema Preamble"
    buffer: list[str] = []

    for line in lines:
        match = _SQL_TABLE_RE.search(line)
        if match:
            if buffer and any(s.strip() and not s.strip().startswith("--") for s in buffer):
                blocks.append((current_section, "\n".join(buffer).strip()))
            current_section = f"Table: {match.group(1)}"
            buffer = [line]
        else:
            buffer.append(line)

    if buffer and any(s.strip() for s in buffer):
        blocks.append((current_section, "\n".join(buffer).strip()))

    return blocks


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into logical heading sections."""
    matches = list(_MD_HEADING_RE.finditer(text))
    if not matches:
        return [("Document", text.strip())]

    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, body))
    return sections


def _window_chunk(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    step = max(1, chunk_size - chunk_overlap)
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start += step
    return chunks


def chunk_file(
    file_path: Path,
    base_dir: Path,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Chunk a SQL schema or Markdown knowledge base file with section metadata."""
    text = file_path.read_text(encoding="utf-8")
    rel_path = str(file_path.relative_to(base_dir))
    doc_type = _infer_doc_type(file_path)

    if file_path.suffix.lower() == ".sql":
        raw_sections = _split_sql_blocks(text)
    else:
        raw_sections = _split_markdown_sections(text)

    result: list[DocumentChunk] = []
    for section, body in raw_sections:
        sub_chunks = _window_chunk(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, sub in enumerate(sub_chunks):
            result.append(
                DocumentChunk(
                    doc_id=_make_doc_id(rel_path, section, idx),
                    source_file=rel_path,
                    section=section,
                    doc_type=doc_type,
                    content=sub,
                )
            )
    return result
