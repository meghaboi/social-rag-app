from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional


@dataclass
class DocumentInfo:
    """Metadata about an indexed document."""
    doc_id: str
    name: str
    path: str
    file_type: str
    size_bytes: int
    num_pages: int
    num_chunks: int
    added_at: str
    text_chars: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkMetadata:
    """Metadata about a single chunk."""
    chunk_id: str
    doc_id: str
    doc_name: str
    page: Optional[int]
    chunk_index: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedChunk:
    """Retrieved chunk with score and metadata."""
    text: str
    score: float
    metadata: Dict[str, Any]
