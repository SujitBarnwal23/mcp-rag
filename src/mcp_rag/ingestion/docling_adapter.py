from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any, Iterable

from mcp_rag.config import IngestionConfig
from mcp_rag.ingestion.types import ImageBlock, PageContent, TableBlock, TextBlock

logger = logging.getLogger("mcp_rag.ingestion")


def _count_pdf_pages(file_path: str) -> int:
    """Return total page count of a PDF without loading images."""
    try:
        import fitz
        with fitz.open(file_path) as doc:
            return len(doc)
    except Exception:
        return 0


class DoclingAdapter:
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".xls", ".xlsx", ".tiff", ".tif", ".png", ".jpg", ".jpeg", ".txt"}

    def __init__(self, config: IngestionConfig | None = None) -> None:
        self._pdf_document = None
        self._pdf_path: str | None = None
        self._config = config or IngestionConfig()
        self._converter = None  # cached across chunks to avoid re-loading models

    # ── public entry points ────────────────────────────────────

    def iter_pages(self, file_path: str) -> Iterable[PageContent]:
        """Yield pages one-by-one (backward-compatible)."""
        for batch in self.iter_page_batches(file_path):
            yield from batch

    def iter_page_batches(self, file_path: str) -> Iterable[list[PageContent]]:
        """Yield page batches (one per chunk) for parallel page processing."""
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported input format: {ext}")

        if ext == ".txt":
            text = path.read_text(encoding="utf-8", errors="replace")
            yield [PageContent(
                page_number=1,
                width=1000.0,
                height=1000.0,
                text_blocks=[TextBlock(block_id="txt-1", text=text, confidence=1.0, provenance="txt")],
            )]
            return

        if ext == ".pdf":
            self._pdf_path = str(path)

        try:
            yield from self._iter_docling_batches(path)
        finally:
            if self._pdf_document is not None:
                try:
                    self._pdf_document.close()
                except Exception:
                    pass
                self._pdf_document = None
                self._pdf_path = None

    # ── Docling conversion (chunked for memory safety) ────────

    def _build_converter(self):
        """Build or return a cached, memory-optimised DocumentConverter."""
        if self._converter is not None:
            return self._converter

        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pipeline_options = PdfPipelineOptions(
            do_ocr=False,                                # we run our own OCR
            images_scale=self._config.images_scale,      # default 0.5
            generate_page_images=False,
            generate_picture_images=False,
        )

        # Reduce Docling internal page-batch to limit peak memory
        try:
            from docling.datamodel.settings import settings as docling_settings
            docling_settings.perf.page_batch_size = self._config.page_batch_size
        except Exception:
            pass

        converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.DOCX,
                             InputFormat.PPTX, InputFormat.IMAGE,
                             InputFormat.HTML, InputFormat.ASCIIDOC,
                             InputFormat.MD],
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                ),
            },
        )
        self._converter = converter
        logger.info("Docling DocumentConverter initialised (cached for reuse)")
        return converter

    def _iter_docling_batches(self, path: Path) -> Iterable[list[PageContent]]:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise RuntimeError(
                "Docling v2 is required as the primary parser. Install with: pip install docling"
            ) from exc

        ext = path.suffix.lower()
        total = _count_pdf_pages(str(path)) if ext == ".pdf" else 0
        chunk = self._config.page_chunk_size

        # For PDFs with many pages, process in chunks to control memory
        if ext == ".pdf" and total > chunk:
            logger.info(
                f"Large PDF ({total} pages) — processing in chunks of {chunk}"
            )
            yield from self._iter_chunked_batches(path, total, chunk)
            return

        # Small docs / non-PDFs: single batch
        converter = self._build_converter()
        converted = converter.convert(str(path))
        document = getattr(converted, "document", converted)

        pages = getattr(document, "pages", None)
        if pages is None:
            pages = self._extract_pages_from_dict(document)

        yield [
            self._normalize_page(raw_page, index)
            for index, raw_page in enumerate(pages, start=1)
        ]

    def _iter_chunked_batches(
        self, path: Path, total_pages: int, chunk_size: int
    ) -> Iterable[list[PageContent]]:
        """Convert a large PDF in page-range chunks, yielding batches for parallel processing."""
        for start in range(1, total_pages + 1, chunk_size):
            end = min(start + chunk_size - 1, total_pages)
            logger.info(f"Processing pages {start}–{end} of {total_pages}")

            converter = self._build_converter()          # cached — no model reload
            try:
                converted = converter.convert(
                    str(path),
                    page_range=(start, end),
                )
            except Exception as exc:
                logger.error(
                    f"Chunk pages {start}–{end} failed: {type(exc).__name__}: {exc}"
                )
                yield [
                    PageContent(
                        page_number=pn, width=1000.0, height=1000.0, text_blocks=[],
                    )
                    for pn in range(start, end + 1)
                ]
                continue

            document = getattr(converted, "document", converted)
            pages = getattr(document, "pages", None)
            if pages is None:
                pages = self._extract_pages_from_dict(document)

            batch = [
                self._normalize_page(raw_page, start + idx)
                for idx, raw_page in enumerate(pages)
            ]
            yield batch

            # Free document data between chunks (converter stays cached)
            del converted, document, pages
            gc.collect()

    def _extract_pages_from_dict(self, document: Any) -> list[dict[str, Any]]:
        if hasattr(document, "model_dump"):
            data = document.model_dump()
        elif hasattr(document, "dict"):
            data = document.dict()
        elif isinstance(document, dict):
            data = document
        else:
            raise RuntimeError("Unable to inspect DoclingDocument structure for pages")

        pages = data.get("pages")
        if not isinstance(pages, list):
            raise RuntimeError("Docling output did not contain pages")
        return pages

    def _normalize_page(self, raw_page: Any, fallback_number: int) -> PageContent:
        page_number = int(
            self._attr(raw_page, "page_no", None)
            or self._attr(raw_page, "page_number", None)
            or fallback_number
        )
        width = float(self._attr(raw_page, "width", 1000.0) or 1000.0)
        height = float(self._attr(raw_page, "height", 1000.0) or 1000.0)

        text_blocks: list[TextBlock] = []
        tables: list[TableBlock] = []
        images: list[ImageBlock] = []
        furniture: list[tuple[float, float, float, float]] = []

        raw_texts = self._attr(raw_page, "text_blocks", []) or []
        for idx, block in enumerate(raw_texts):
            text = self._attr(block, "text", "")
            bbox = self._bbox(self._attr(block, "bbox", None))
            confidence = float(self._attr(block, "confidence", 1.0) or 0.0)
            provenance = self._attr(block, "provenance", "docling")
            block_type = str(self._attr(block, "type", "text")).lower()
            if block_type in {"header", "footer", "furniture"} and bbox:
                furniture.append(bbox)
                continue
            text_blocks.append(
                TextBlock(
                    block_id=f"p{page_number}-t{idx}",
                    text=str(text),
                    bbox=bbox,
                    confidence=confidence,
                    provenance=str(provenance),
                )
            )

        raw_tables = self._attr(raw_page, "tables", []) or []
        for idx, table in enumerate(raw_tables):
            table_md = self._attr(table, "markdown", "") or self._attr(table, "text", "")
            tables.append(
                TableBlock(
                    table_id=f"p{page_number}-tb{idx}",
                    markdown=str(table_md),
                    bbox=self._bbox(self._attr(table, "bbox", None)),
                    provenance=str(self._attr(table, "provenance", "docling")),
                )
            )

        raw_images = self._attr(raw_page, "images", []) or []
        for idx, image in enumerate(raw_images):
            images.append(
                ImageBlock(
                    image_id=f"p{page_number}-im{idx}",
                    bbox=self._bbox(self._attr(image, "bbox", None)),
                    caption=str(self._attr(image, "caption", "")),
                    provenance=str(self._attr(image, "provenance", "docling")),
                    image_bytes=self._extract_image_bytes(image),
                )
            )

        page_image_bytes = self._extract_page_image_bytes(raw_page)

        # If Docling didn't provide a page image, set up lazy PDF rendering
        if not page_image_bytes and self._pdf_path:
            page_image_supplier = lambda: self._render_pdf_page(page_number)
        elif page_image_bytes:
            page_image_supplier = lambda b=page_image_bytes: b
        else:
            page_image_supplier = None

        return PageContent(
            page_number=page_number,
            width=width,
            height=height,
            text_blocks=text_blocks,
            tables=tables,
            images=images,
            furniture_bboxes=furniture,
            page_image_supplier=page_image_supplier,
        )

    @staticmethod
    def _attr(obj: Any, key: str, default: Any) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @staticmethod
    def _bbox(raw_bbox: Any) -> tuple[float, float, float, float] | None:
        if raw_bbox is None:
            return None
        if isinstance(raw_bbox, dict):
            x0 = raw_bbox.get("x0", raw_bbox.get("l", 0.0))
            y0 = raw_bbox.get("y0", raw_bbox.get("t", 0.0))
            x1 = raw_bbox.get("x1", raw_bbox.get("r", 0.0))
            y1 = raw_bbox.get("y1", raw_bbox.get("b", 0.0))
            return float(x0), float(y0), float(x1), float(y1)
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            return float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3])
        for attrs in (("x0", "y0", "x1", "y1"), ("l", "t", "r", "b")):
            if all(hasattr(raw_bbox, a) for a in attrs):
                return tuple(float(getattr(raw_bbox, a)) for a in attrs)  # type: ignore[return-value]
        return None

    @staticmethod
    def _extract_image_bytes(image_obj: Any) -> bytes | None:
        return DoclingAdapter._extract_bytes_from_any(image_obj, ("image", "bytes", "image_bytes"))

    @staticmethod
    def _extract_page_image_bytes(raw_page: Any) -> bytes | None:
        return DoclingAdapter._extract_bytes_from_any(raw_page, ("page_image", "image", "page_image_bytes"))

    @staticmethod
    def _extract_bytes_from_any(obj: Any, keys: tuple[str, ...]) -> bytes | None:
        if isinstance(obj, dict):
            for key in keys:
                payload = obj.get(key)
                if isinstance(payload, bytes):
                    return payload
            return None

        for key in keys:
            payload = getattr(obj, key, None)
            if isinstance(payload, bytes):
                return payload
        return None

    def _render_pdf_page(self, page_number: int) -> bytes:
        """
        Render a PDF page to PNG bytes when Docling doesn't provide page images.
        Uses PyMuPDF (fitz) as the primary renderer.
        """
        if not self._pdf_path:
            return b""

        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            # Log and return empty if PyMuPDF not available
            import logging
            logger = logging.getLogger("mcp_rag.ingestion")
            logger.warning(f"PyMuPDF not installed - cannot render PDF page {page_number}. Install with: pip install pymupdf")
            return b""

        try:
            # Lazy-load PDF document
            if self._pdf_document is None:
                self._pdf_document = fitz.open(self._pdf_path)

            # Page numbers in PyMuPDF are 0-indexed
            page = self._pdf_document.load_page(page_number - 1)
            
            # Render at 150 DPI for good OCR quality
            zoom = 150 / 72  # 72 is default DPI
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            
            png_bytes = pix.tobytes("png")
            
            import logging
            logger = logging.getLogger("mcp_rag.ingestion")
            logger.info(f"Rendered PDF page {page_number} to {len(png_bytes)} bytes")
            
            return png_bytes
        except Exception as e:
            import logging
            logger = logging.getLogger("mcp_rag.ingestion")
            logger.error(f"Failed to render PDF page {page_number}: {type(e).__name__}: {e}")
            return b""
