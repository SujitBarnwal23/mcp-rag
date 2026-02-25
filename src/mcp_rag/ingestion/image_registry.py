from __future__ import annotations

import io
from dataclasses import dataclass, field


@dataclass(slots=True)
class ImageRegistry:
    _cache: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def compute_phash(image_bytes: bytes) -> str:
        try:
            import imagehash
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                "imagehash and Pillow are required for perceptual dedup. "
                "Install with: pip install imagehash pillow"
            ) from exc

        with Image.open(io.BytesIO(image_bytes)) as image:
            return str(imagehash.phash(image.convert("RGB")))

    def get(self, phash: str) -> str | None:
        return self._cache.get(phash)

    def set(self, phash: str, markdown: str) -> None:
        self._cache[phash] = markdown
