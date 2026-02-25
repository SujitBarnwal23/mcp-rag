from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from mcp_rag.api.schemas import DocumentIngestRequest, DocumentIngestResponse
from mcp_rag.config import IngestionConfig
from mcp_rag.ingestion.docling_adapter import DoclingAdapter
from mcp_rag.ingestion.ocr import SelectiveOCREngine
from mcp_rag.ingestion.pipeline import DocumentIngestionPipeline, validate_input_path
from mcp_rag.vision.gemini_vision import GeminiVisionClient

logging.basicConfig(
    level=logging.DEBUG,  # Changed to DEBUG for troubleshooting
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("mcp_rag.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="MCP RAG API",
    description="Enterprise document ingestion to RAG-ready Markdown",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "mcp-rag-api"}


@app.post("/v1/mcp/rag", response_model=DocumentIngestResponse)
async def ingest_document(request: DocumentIngestRequest) -> DocumentIngestResponse:
    """
    Ingest a document and convert it to RAG-ready Markdown.
    
    Uses Docling v2 for parsing, selective OCR for low-confidence regions,
    and Gemini Vision for semantic chart/diagram explanation.
    """
    logger.info(f"Ingestion request received: {request.file_path}")
    
    try:
        normalized_path = validate_input_path(request.file_path)
    except FileNotFoundError as exc:
        logger.error(f"File not found: {request.file_path}")
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        logger.error(f"Invalid file path: {request.file_path}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        config = IngestionConfig(
            ocr_confidence_threshold=request.ocr_confidence_threshold,
            ocr_concurrency=request.ocr_concurrency,
            vision_concurrency=request.vision_concurrency,
        )
        
        logger.info(f"Starting ingestion: ocr_workers={config.ocr_concurrency}, vision_workers={config.vision_concurrency}")
        
        pipeline = DocumentIngestionPipeline(
            config=config,
            parser=DoclingAdapter(config=config),
            ocr_engine=SelectiveOCREngine(confidence_threshold=request.ocr_confidence_threshold),
            vision_client=GeminiVisionClient(model=request.vision_model) if config.enable_vision else None,
        )

        async def log_progress(event):
            event_type = event.get("event")
            if event_type == "page_skeleton":
                page_num = event.get('page')
                metrics = event.get('metrics', {})
                if metrics.get('scanned_pages', 0) > 0:
                    logger.info(f"Page {page_num}: skeleton ready (scanned page - using fallback OCR)")
                else:
                    logger.info(f"Page {page_num}: skeleton ready")
            elif event_type == "page_complete":
                logger.info(f"Page {event.get('page')}: complete")
            elif event_type == "page_error":
                logger.warning(f"Page {event.get('page')}: failed - {event.get('error', 'unknown')}")
            elif event_type == "final":
                metrics = event.get("metrics", {})
                scanned = metrics.get('scanned_pages', 0)
                if scanned > 0:
                    logger.info(f"Ingestion complete: {metrics.get('pages_processed')}/{metrics.get('pages_total')} pages, {metrics.get('pages_failed', 0)} failed, {scanned} scanned")
                else:
                    logger.info(f"Ingestion complete: {metrics.get('pages_processed')}/{metrics.get('pages_total')} pages, {metrics.get('pages_failed', 0)} failed")

        result = await pipeline.ingest_document(normalized_path, stream_callback=log_progress)
        
        logger.info(f"Returning markdown ({len(result.markdown)} chars) with metrics")
        
        return DocumentIngestResponse(
            markdown=result.markdown,
            metrics=result.metrics,  # type: ignore
            source_copy_path=result.source_copy_path,
            markdown_file_path=result.markdown_file_path,
        )
    except Exception as exc:
        logger.exception("Ingestion pipeline failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(exc)}") from exc


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
