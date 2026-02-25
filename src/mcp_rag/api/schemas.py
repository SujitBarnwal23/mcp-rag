from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentIngestRequest(BaseModel):
    file_path: str = Field(..., description="Absolute path to the document file")
    ocr_confidence_threshold: float = Field(0.7, ge=0.0, le=1.0, description="OCR confidence threshold")
    ocr_concurrency: int = Field(12, ge=1, le=32, description="OCR worker pool size")
    vision_concurrency: int = Field(3, ge=1, le=10, description="Vision worker pool size")
    vision_model: str = Field("gemini-2.5-flash", description="Gemini model for vision tasks")


class IngestionMetricsResponse(BaseModel):
    pages_total: int
    pages_processed: int
    pages_failed: int
    scanned_pages: int
    text_blocks: int
    ocr_blocks: int
    ocr_errors: int
    images_total: int
    images_decorative: int
    images_semantic: int
    vision_calls: int
    vision_errors: int
    vision_dedup_hits: int
    tables_total: int
    tables_from_docling: int
    tables_from_image: int
    processing_time_ms: int


class DocumentIngestResponse(BaseModel):
    markdown: str = Field(..., description="Final assembled markdown output")
    metrics: IngestionMetricsResponse = Field(..., description="Ingestion metrics")
    source_copy_path: str | None = Field(None, description="Path to the source file copy in temp folder")
    markdown_file_path: str | None = Field(None, description="Path to the saved .md output file in temp folder")
