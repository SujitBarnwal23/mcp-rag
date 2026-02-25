from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from mcp_rag.config import IngestionConfig
from mcp_rag.ingestion.docling_adapter import DoclingAdapter
from mcp_rag.ingestion.ocr import SelectiveOCREngine
from mcp_rag.ingestion.pipeline import DocumentIngestionPipeline, validate_input_path
from mcp_rag.vision.gemini_vision import GeminiVisionClient


async def _stream_event_to_context(ctx: Any, event: dict[str, Any]) -> None:
    if ctx is None:
        return

    if hasattr(ctx, "report_progress"):
        page = int(event.get("page", 0))
        total = int(event.get("metrics", {}).get("pages_total", 0))
        message = f"{event.get('event')} page={page}"
        try:
            await ctx.report_progress(progress=page, total=total if total > 0 else None, message=message)
            return
        except Exception:
            pass

    if hasattr(ctx, "info"):
        try:
            await ctx.info(event)
        except Exception:
            pass


def register_document_ingest_tool(mcp: FastMCP) -> None:
    @mcp.tool(
        name="document_ingest_to_markdown",
        description=(
            "Enterprise document ingestion tool. Parses document with Docling first, "
            "builds page-wise markdown skeleton, applies selective OCR and limited chart/diagram vision, "
            "and returns final markdown plus detailed ingestion metrics."
        ),
    )
    async def document_ingest_to_markdown(
        file_path: str,
        ocr_confidence_threshold: float = 0.7,
        ocr_concurrency: int = 12,
        vision_concurrency: int = 3,
        vision_model: str = "gemini-2.5-flash",
        ctx: Any = None,
    ) -> dict[str, Any]:
        normalized_path = validate_input_path(file_path)

        config = IngestionConfig(
            ocr_confidence_threshold=ocr_confidence_threshold,
            ocr_concurrency=ocr_concurrency,
            vision_concurrency=vision_concurrency,
        )
        pipeline = DocumentIngestionPipeline(
            config=config,
            parser=DoclingAdapter(config=config),
            ocr_engine=SelectiveOCREngine(confidence_threshold=ocr_confidence_threshold),
            vision_client=GeminiVisionClient(model=vision_model) if config.enable_vision else None,
        )

        result = await pipeline.ingest_document(
            normalized_path,
            stream_callback=(lambda event: _stream_event_to_context(ctx, event)),
        )
        return {
            "markdown": result.markdown,
            "metrics": result.metrics,
            "source_copy_path": result.source_copy_path,
            "markdown_file_path": result.markdown_file_path,
        }

    _ = document_ingest_to_markdown
