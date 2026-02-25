from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class IngestionMetrics:
    pages_total: int = 0
    pages_processed: int = 0
    pages_failed: int = 0
    scanned_pages: int = 0
    text_blocks: int = 0
    ocr_blocks: int = 0
    ocr_errors: int = 0
    images_total: int = 0
    images_decorative: int = 0
    images_semantic: int = 0
    vision_calls: int = 0
    vision_errors: int = 0
    vision_dedup_hits: int = 0
    tables_total: int = 0
    tables_from_docling: int = 0
    tables_from_image: int = 0
    processing_time_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
