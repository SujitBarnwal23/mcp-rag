from __future__ import annotations

import io
from typing import Iterable


def bbox_area_ratio(bbox: tuple[float, float, float, float] | None, width: float, height: float) -> float:
    if not bbox or width <= 0 or height <= 0:
        return 0.0
    x0, y0, x1, y1 = bbox
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return area / (width * height)


def crop_image_region(
    page_image_bytes: bytes,
    bbox: tuple[float, float, float, float] | None,
    page_width: float,
    page_height: float,
) -> bytes:
    if not bbox:
        return b""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for image cropping. Install with: pip install pillow") from exc

    with Image.open(io.BytesIO(page_image_bytes)) as image:
        img_w, img_h = image.size
        x0, y0, x1, y1 = bbox

        left = max(0, int((x0 / max(page_width, 1.0)) * img_w))
        top = max(0, int((y0 / max(page_height, 1.0)) * img_h))
        right = min(img_w, int((x1 / max(page_width, 1.0)) * img_w))
        bottom = min(img_h, int((y1 / max(page_height, 1.0)) * img_h))

        if right <= left or bottom <= top:
            return b""

        crop = image.crop((left, top, right, bottom)).convert("RGB")
        output = io.BytesIO()
        crop.save(output, format="PNG")
        return output.getvalue()


def markdown_table_from_rows(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    max_cols = max(len(row) for row in rows)
    norm_rows = [row + [""] * (max_cols - len(row)) for row in rows]

    header = norm_rows[0]
    separator = ["---"] * max_cols
    lines = [
        "| " + " | ".join(cell.strip() for cell in header) + " |",
        "| " + " | ".join(separator) + " |",
    ]

    for row in norm_rows[1:]:
        lines.append("| " + " | ".join(cell.strip() for cell in row) + " |")

    return "\n".join(lines)


def text_to_rows(text: str) -> list[list[str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    rows: list[list[str]] = []
    for line in lines:
        if "|" in line:
            parts = [part.strip() for part in line.split("|") if part.strip()]
        elif "\t" in line:
            parts = [part.strip() for part in line.split("\t")]
        else:
            parts = [part.strip() for part in line.split()]
        if parts:
            rows.append(parts)
    return rows


def join_markdown_sections(sections: Iterable[str]) -> str:
    cleaned = [section.strip() for section in sections if section and section.strip()]
    return "\n\n".join(cleaned)
