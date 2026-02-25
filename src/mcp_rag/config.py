from dataclasses import dataclass
from pathlib import Path


# Default temp folder lives alongside the project root
DEFAULT_OUTPUT_DIR = Path.cwd() / "temp"


@dataclass(slots=True)
class IngestionConfig:
    ocr_confidence_threshold: float = 0.7
    ocr_concurrency: int = 12
    vision_concurrency: int = 3
    decorative_top_bottom_ratio: float = 0.12
    decorative_small_area_ratio: float = 0.015
    semantic_large_area_ratio: float = 0.10
    max_caption_scan_blocks: int = 3
    output_dir: Path = DEFAULT_OUTPUT_DIR
    # ── Memory-management knobs ──────────────────────────────
    page_chunk_size: int = 20          # pages per Docling conversion batch
    images_scale: float = 0.5          # Docling page-image scale (lower = less RAM)
    page_batch_size: int = 2           # Docling internal pages-per-stage batch
    # ── Vision-based extraction (table & page structure) ─────
    enable_vision: bool = False                # master switch – set True when a vision backend is available
    use_vision_for_tables: bool = False        # use vision to extract table markdown (preserves structure)
    use_vision_for_scanned_pages: bool = False # use vision for full-page structured markdown on scanned pages
    # ── Parallelism ──────────────────────────────────────────
    page_concurrency: int = 4              # max pages processed in parallel per chunk
