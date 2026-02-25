from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


BBox = tuple[float, float, float, float]


@dataclass(slots=True)
class TextBlock:
    block_id: str
    text: str
    bbox: Optional[BBox] = None
    confidence: float = 1.0
    provenance: Optional[str] = None


@dataclass(slots=True)
class TableBlock:
    table_id: str
    markdown: str = ""
    bbox: Optional[BBox] = None
    provenance: Optional[str] = None
    image_bytes: Optional[bytes] = None


@dataclass(slots=True)
class ImageBlock:
    image_id: str
    bbox: Optional[BBox]
    caption: str = ""
    provenance: Optional[str] = None
    image_bytes: Optional[bytes] = None


@dataclass(slots=True)
class PageContent:
    page_number: int
    width: float
    height: float
    text_blocks: list[TextBlock] = field(default_factory=list)
    tables: list[TableBlock] = field(default_factory=list)
    images: list[ImageBlock] = field(default_factory=list)
    furniture_bboxes: list[BBox] = field(default_factory=list)
    page_image_supplier: Optional[Callable[[], bytes]] = None


@dataclass(slots=True)
class IngestionResult:
    markdown: str
    metrics: dict
    source_copy_path: Optional[str] = None
    markdown_file_path: Optional[str] = None
