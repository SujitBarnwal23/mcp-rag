from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from mcp_rag.config import IngestionConfig
from mcp_rag.ingestion.docling_adapter import DoclingAdapter
from mcp_rag.ingestion.image_registry import ImageRegistry
from mcp_rag.ingestion.ocr import OCRResult, SelectiveOCREngine
from mcp_rag.ingestion.types import ImageBlock, IngestionResult, PageContent, TableBlock, TextBlock
from mcp_rag.ingestion.utils import (
    bbox_area_ratio,
    crop_image_region,
    join_markdown_sections,
    markdown_table_from_rows,
    text_to_rows,
)
from mcp_rag.metrics import IngestionMetrics
from mcp_rag.vision.gemini_vision import GeminiVisionClient

logger = logging.getLogger("mcp_rag.ingestion")

# ── Suppress noisy third-party debug logs ───────────────────
logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("PIL.PngImagePlugin").setLevel(logging.WARNING)


@dataclass(slots=True)
class _Replacement:
    token: str
    markdown: str


class DocumentIngestionPipeline:
    def __init__(
        self,
        config: IngestionConfig,
        parser: DoclingAdapter,
        ocr_engine: SelectiveOCREngine,
        vision_client: GeminiVisionClient | None = None,
    ) -> None:
        self.config = config
        self.parser = parser
        self.ocr_engine = ocr_engine
        self.vision_client = vision_client
        self._vision_enabled = (
            config.enable_vision
            and vision_client is not None
            and getattr(vision_client, "enabled", False)
        )
        self.metrics = IngestionMetrics()
        self.image_registry = ImageRegistry()
        self._small_image_seen: set[str] = set()
        self._ocr_semaphore = asyncio.Semaphore(self.config.ocr_concurrency)
        self._vision_semaphore = asyncio.Semaphore(self.config.vision_concurrency)
        self._page_semaphore = asyncio.Semaphore(self.config.page_concurrency)

    async def ingest_document(
        self,
        file_path: str,
        stream_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> IngestionResult:
        started = time.perf_counter()
        assembled_pages: list[tuple[int, str]] = []

        for batch in self.parser.iter_page_batches(file_path):
            # ── Process all pages in this batch concurrently ──
            page_coros = [
                self._process_single_page(page, stream_callback)
                for page in batch
            ]
            results = await asyncio.gather(*page_coros, return_exceptions=True)

            for page, result in zip(batch, results):
                if isinstance(result, Exception):
                    self.metrics.pages_failed += 1
                    error_md = (
                        f"## Page {page.page_number}\n\n"
                        f"_Page processing failed: {type(result).__name__}: {result}_\n"
                    )
                    assembled_pages.append((page.page_number, error_md))
                    await self._emit(
                        stream_callback,
                        {
                            "event": "page_error",
                            "page": page.page_number,
                            "error": str(result),
                            "metrics": self.metrics.to_dict(),
                        },
                    )
                else:
                    assembled_pages.append((page.page_number, result))

        # Sort by page number (parallel processing may reorder)
        assembled_pages.sort(key=lambda x: x[0])

        self.metrics.processing_time_ms = int((time.perf_counter() - started) * 1000)
        final_markdown = join_markdown_sections([md for _, md in assembled_pages])

        # ── Save to temp folder ──────────────────────────────────
        source_copy_path, markdown_file_path = self._save_to_output_dir(
            file_path, final_markdown
        )

        await self._emit(
            stream_callback,
            {
                "event": "final",
                "markdown": final_markdown,
                "metrics": self.metrics.to_dict(),
                "source_copy_path": source_copy_path,
                "markdown_file_path": markdown_file_path,
            },
        )
        return IngestionResult(
            markdown=final_markdown,
            metrics=self.metrics.to_dict(),
            source_copy_path=source_copy_path,
            markdown_file_path=markdown_file_path,
        )

    async def _process_single_page(
        self,
        page: PageContent,
        stream_callback: Callable[[dict[str, Any]], Awaitable[None]] | None,
    ) -> str:
        """Process a single page.  Designed to run concurrently via asyncio.gather."""
        async with self._page_semaphore:
            self.metrics.pages_total += 1

            page_skeleton, page_tokens, tasks = await self._build_page_skeleton_and_tasks(page)
            await self._emit(
                stream_callback,
                {
                    "event": "page_skeleton",
                    "page": page.page_number,
                    "markdown": page_skeleton,
                    "metrics": self.metrics.to_dict(),
                },
            )

            if tasks:
                replacements = await asyncio.gather(*tasks, return_exceptions=True)
                for replacement in replacements:
                    if isinstance(replacement, Exception):
                        continue
                    if replacement is None:
                        continue
                    page_tokens[replacement.token] = replacement.markdown

            final_page = page_skeleton
            for token, markdown in page_tokens.items():
                final_page = final_page.replace(token, markdown)

            self.metrics.pages_processed += 1

            await self._emit(
                stream_callback,
                {
                    "event": "page_complete",
                    "page": page.page_number,
                    "markdown": final_page,
                    "metrics": self.metrics.to_dict(),
                },
            )
            return final_page

    async def _build_page_skeleton_and_tasks(
        self,
        page: PageContent,
    ) -> tuple[str, dict[str, str], list[asyncio.Task[_Replacement | None]]]:
        lines: list[str] = [f"## Page {page.page_number}"]
        replacements: dict[str, str] = {}
        tasks: list[asyncio.Task[_Replacement | None]] = []

        page_image_bytes = page.page_image_supplier() if page.page_image_supplier else b""
        
        logger.debug(f"Page {page.page_number}: text_blocks={len(page.text_blocks)}, has_image={len(page_image_bytes) > 0}, image_bytes={len(page_image_bytes)}")

        # Track if we found any content
        has_text_blocks = False

        for block in page.text_blocks:
            if self._is_furniture(block, page.furniture_bboxes):
                continue
            self.metrics.text_blocks += 1
            has_text_blocks = True

            if self.ocr_engine.should_run_fallback_ocr(block.text, block.confidence) and block.bbox and page_image_bytes:
                token = f"[TEXT:{block.block_id}]"
                lines.append(token)
                tasks.append(
                    asyncio.create_task(
                        self._resolve_text_block_with_ocr(
                            token=token,
                            block=block,
                            page=page,
                            page_image_bytes=page_image_bytes,
                        )
                    )
                )
            else:
                if block.text.strip():
                    lines.append(block.text.strip())

        # Debug logging for scanned page detection
        total_blocks = len(page.text_blocks)
        has_image = bool(page_image_bytes)
        
        # Fallback for scanned pages with no text blocks extracted by Docling
        if not has_text_blocks:
            if has_image:
                self.metrics.scanned_pages += 1
                token = f"[SCANNED_PAGE:{page.page_number}]"
                lines.append(token)
                tasks.append(
                    asyncio.create_task(
                        self._resolve_scanned_page(
                            token=token,
                            page_number=page.page_number,
                            page_image_bytes=page_image_bytes,
                        )
                    )
                )
            else:
                # No text blocks AND no page image - likely a blank page or extraction failure
                lines.append(f"_No content extracted from page {page.page_number} (no text blocks, no page image)_")

        for table in page.tables:
            self.metrics.tables_total += 1
            token = f"[TABLE:{table.table_id}]"
            lines.append(token)

            if table.markdown.strip():
                self.metrics.tables_from_docling += 1
                replacements[token] = table.markdown.strip()
            else:
                tasks.append(
                    asyncio.create_task(
                        self._resolve_table_from_image(
                            token=token,
                            table=table,
                            page=page,
                            page_image_bytes=page_image_bytes,
                        )
                    )
                )

        # ── Image / figure processing (requires vision backend) ──
        if self._vision_enabled:
            for image in page.images:
                self.metrics.images_total += 1
                classification = self._classify_image(image, page, page_image_bytes)
                if classification == "decorative":
                    self.metrics.images_decorative += 1
                    continue

                self.metrics.images_semantic += 1
                token = f"[FIGURE:{image.image_id}]"
                lines.append(token)
                tasks.append(
                    asyncio.create_task(
                        self._resolve_semantic_figure(
                            token=token,
                            image=image,
                            page=page,
                            page_image_bytes=page_image_bytes,
                        )
                    )
                )
        else:
            # Vision disabled – skip figures entirely (images counted but not processed)
            self.metrics.images_total += len(page.images)

        return "\n\n".join(lines), replacements, tasks

    async def _resolve_text_block_with_ocr(
        self,
        token: str,
        block: TextBlock,
        page: PageContent,
        page_image_bytes: bytes,
    ) -> _Replacement | None:
        cropped = crop_image_region(page_image_bytes, block.bbox, page.width, page.height)
        if not cropped:
            return _Replacement(token=token, markdown=block.text.strip())

        try:
            async with self._ocr_semaphore:
                result = await self.ocr_engine.run_on_cropped_region(cropped)
                self.metrics.ocr_blocks += 1

            final_text = result.text.strip() if result.text.strip() else block.text.strip()
            return _Replacement(token=token, markdown=final_text)
        except Exception:
            self.metrics.ocr_errors += 1
            return _Replacement(token=token, markdown=block.text.strip())

    async def _resolve_scanned_page(
        self,
        token: str,
        page_number: int,
        page_image_bytes: bytes,
    ) -> _Replacement | None:
        """
        Fallback for scanned pages with no Docling text blocks.
        Strategy: OCR first (fast + reliable), then vision only when tables detected.
        """
        if not page_image_bytes:
            return _Replacement(token=token, markdown="_Empty scanned page - no image data available._")

        # ── 1. Always run OCR first (fast, reliable) ─────────────────────
        ocr_text = ""
        try:
            async with self._ocr_semaphore:
                result = await self.ocr_engine.run_on_cropped_region(page_image_bytes)
                self.metrics.ocr_blocks += 1
            ocr_text = result.text.strip()
        except Exception as e:
            self.metrics.ocr_errors += 1
            logger.warning(f"Page {page_number}: OCR failed ({type(e).__name__}: {e})")

        # ── 2. Selective vision: only if OCR output suggests tables exist ──
        if (
            self._vision_enabled
            and self.config.use_vision_for_scanned_pages
            and ocr_text
            and self._text_likely_has_table(ocr_text)
        ):
            try:
                async with self._vision_semaphore:
                    structured_md = await asyncio.to_thread(
                        self.vision_client.extract_page_structured_markdown,
                        page_image_bytes,
                    )
                    self.metrics.vision_calls += 1

                if structured_md.strip():
                    logger.info(
                        f"Page {page_number}: vision structured extraction OK "
                        f"({len(structured_md)} chars)"
                    )
                    return _Replacement(token=token, markdown=structured_md.strip())
            except Exception as exc:
                self.metrics.vision_errors += 1
                logger.warning(
                    f"Page {page_number}: vision failed "
                    f"({type(exc).__name__}: {exc}), using OCR text"
                )

        # ── 3. Return OCR text ──────────────────────────────────────────
        if ocr_text:
            return _Replacement(token=token, markdown=ocr_text)
        return _Replacement(
            token=token,
            markdown="_Scanned page - no text extracted._",
        )

    @staticmethod
    def _text_likely_has_table(text: str) -> bool:
        """Heuristic: detect if OCR text likely contains tabular data."""
        lines = [l for l in text.splitlines() if l.strip()]
        if len(lines) < 3:
            return False

        # Lines with 3+ distinct number groups (financial tables)
        numeric_lines = sum(
            1 for line in lines
            if len(re.findall(r"[\d,]+\.?\d*", line)) >= 3
        )
        if numeric_lines >= 3:
            return True

        # Tab-separated or pipe-separated content
        delimited = sum(1 for l in lines if l.count("\t") >= 2 or l.count("|") >= 2)
        if delimited >= 3:
            return True

        # Consistent multi-space separation (column alignment)
        spaced = sum(1 for l in lines if len(re.findall(r" {3,}", l)) >= 2)
        if spaced >= 5:
            return True

        return False

    async def _resolve_table_from_image(
        self,
        token: str,
        table: TableBlock,
        page: PageContent,
        page_image_bytes: bytes,
    ) -> _Replacement | None:
        table_image = table.image_bytes
        if not table_image and table.bbox and page_image_bytes:
            table_image = crop_image_region(page_image_bytes, table.bbox, page.width, page.height)

        if not table_image:
            return _Replacement(token=token, markdown="")

        # ── 1. Vision-based table extraction (preserves row/column structure) ──
        if self._vision_enabled and self.config.use_vision_for_tables:
            try:
                async with self._vision_semaphore:
                    table_md = await asyncio.to_thread(
                        self.vision_client.extract_table_markdown,
                        table_image,
                    )
                    self.metrics.vision_calls += 1

                if table_md.strip():
                    self.metrics.tables_from_image += 1
                    logger.info(f"Table {table.table_id}: vision extraction OK")
                    return _Replacement(token=token, markdown=table_md.strip())
            except Exception as exc:
                self.metrics.vision_errors += 1
                logger.warning(
                    f"Table {table.table_id}: vision extraction failed ({type(exc).__name__}), falling back to OCR"
                )

        # ── 2. OCR fallback ──────────────────────────────────────────────────
        async with self._ocr_semaphore:
            ocr: OCRResult = await self.ocr_engine.run_on_cropped_region(table_image)
            self.metrics.ocr_blocks += 1

        rows = text_to_rows(ocr.text)
        table_md = markdown_table_from_rows(rows) if rows else ""

        self.metrics.tables_from_image += 1
        body = table_md if table_md else "_Unable to fully reconstruct table from image._"
        return _Replacement(token=token, markdown=body)

    async def _resolve_semantic_figure(
        self,
        token: str,
        image: ImageBlock,
        page: PageContent,
        page_image_bytes: bytes,
    ) -> _Replacement | None:
        cropped = image.image_bytes
        if not cropped and image.bbox and page_image_bytes:
            cropped = crop_image_region(page_image_bytes, image.bbox, page.width, page.height)
        if not cropped:
            return _Replacement(token=token, markdown="")

        explanation = await self._vision_with_dedup(cropped)
        markdown = explanation.strip() if explanation.strip() else "_Figure detected but no semantic summary generated._"
        return _Replacement(token=token, markdown=markdown)

    async def _vision_with_dedup(self, image_bytes: bytes) -> str:
        phash = self.image_registry.compute_phash(image_bytes)
        cached = self.image_registry.get(phash)
        if cached is not None:
            self.metrics.vision_dedup_hits += 1
            return cached

        try:
            async with self._vision_semaphore:
                output = await asyncio.to_thread(self.vision_client.explain_chart_or_diagram, image_bytes)
                self.metrics.vision_calls += 1

            cleaned = output.strip()
            self.image_registry.set(phash, cleaned)
            return cleaned
        except Exception:
            self.metrics.vision_errors += 1
            return ""

    def _classify_image(self, image: ImageBlock, page: PageContent, page_image_bytes: bytes) -> str:
        area_ratio = bbox_area_ratio(image.bbox, page.width, page.height)
        if image.bbox is None:
            return "decorative"

        x0, y0, x1, y1 = image.bbox
        caption = image.caption.lower()
        top_band = page.height * self.config.decorative_top_bottom_ratio
        bottom_threshold = page.height * (1.0 - self.config.decorative_top_bottom_ratio)

        near_top_or_bottom = y1 <= top_band or y0 >= bottom_threshold
        small = area_ratio <= self.config.decorative_small_area_ratio

        candidate_bytes = image.image_bytes
        if not candidate_bytes and image.bbox and page_image_bytes:
            candidate_bytes = crop_image_region(page_image_bytes, image.bbox, page.width, page.height)

        if candidate_bytes and small and near_top_or_bottom:
            try:
                logo_hash = self.image_registry.compute_phash(candidate_bytes)
                if logo_hash in self._small_image_seen:
                    return "decorative"
                self._small_image_seen.add(logo_hash)
            except Exception:
                pass

        if near_top_or_bottom and small:
            return "decorative"

        if any(keyword in caption for keyword in ("figure", "chart", "graph", "diagram")):
            return "semantic"

        if area_ratio >= self.config.semantic_large_area_ratio:
            return "semantic"

        return "decorative"

    @staticmethod
    def _is_furniture(block: TextBlock, furniture_bboxes: list[tuple[float, float, float, float]]) -> bool:
        if not block.bbox or not furniture_bboxes:
            return False
        x0, y0, x1, y1 = block.bbox
        for fx0, fy0, fx1, fy1 in furniture_bboxes:
            if x0 >= fx0 and y0 >= fy0 and x1 <= fx1 and y1 <= fy1:
                return True
        return False

    @staticmethod
    async def _emit(
        callback: Callable[[dict[str, Any]], Awaitable[None]] | None,
        event: dict[str, Any],
    ) -> None:
        if callback is None:
            return
        await callback(event)

    # ── Temp-folder persistence ──────────────────────────────────────

    def _save_to_output_dir(
        self, source_file_path: str, markdown: str
    ) -> tuple[str | None, str | None]:
        """Copy the source file and write the .md output to a timestamped temp sub-folder."""
        try:
            source = Path(source_file_path)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            stem = source.stem  # e.g. "scansmpl"
            run_dir = self.config.output_dir / f"{ts}_{stem}"
            run_dir.mkdir(parents=True, exist_ok=True)

            # 1. Copy the original source file
            dest_source = run_dir / source.name
            shutil.copy2(str(source), str(dest_source))
            logger.info(f"Source file saved to: {dest_source}")

            # 2. Write the markdown output
            md_filename = f"{stem}.md"
            dest_md = run_dir / md_filename
            dest_md.write_text(markdown, encoding="utf-8")
            logger.info(f"Markdown output saved to: {dest_md}")

            return str(dest_source), str(dest_md)
        except Exception:
            logger.exception("Failed to save files to temp folder")
            return None, None


def validate_input_path(file_path: str) -> str:
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {file_path}")
    return str(path)
