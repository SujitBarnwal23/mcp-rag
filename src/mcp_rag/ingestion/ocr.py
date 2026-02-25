from __future__ import annotations

import asyncio
import io
import logging
from dataclasses import dataclass

import numpy as np
from PIL import Image

logger = logging.getLogger("mcp_rag.ocr")


@dataclass(slots=True)
class OCRResult:
    text: str
    confidence: float


class SelectiveOCREngine:
    def __init__(self, confidence_threshold: float = 0.7) -> None:
        self.confidence_threshold = confidence_threshold
        self._engine = None

    def should_run_fallback_ocr(self, text: str, confidence: float) -> bool:
        return (not text.strip()) or confidence < self.confidence_threshold

    def _get_engine(self):
        if self._engine is not None:
            return self._engine

        # Use RapidOCR (already installed via docling) as the primary OCR engine
        try:
            from rapidocr import RapidOCR
            self._engine = RapidOCR()
            logger.info("OCR engine initialized: RapidOCR")
            return self._engine
        except ImportError:
            logger.debug("RapidOCR not available, trying PaddleOCR")

        # Fallback to PaddleOCR
        try:
            from paddleocr import PaddleOCR
            self._engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            logger.info("OCR engine initialized: PaddleOCR")
            return self._engine
        except ImportError:
            pass

        raise RuntimeError(
            "No OCR engine available. Install rapidocr or paddleocr: "
            "pip install rapidocr-onnxruntime  OR  pip install paddleocr"
        )

    def _ocr_sync(self, image_bytes: bytes) -> OCRResult:
        if not image_bytes:
            return OCRResult(text="", confidence=0.0)

        with Image.open(io.BytesIO(image_bytes)).convert("RGB") as img:
            image_arr = np.array(img)

        engine = self._get_engine()
        engine_type = type(engine).__name__

        if engine_type == "RapidOCR":
            return self._parse_rapidocr(engine, image_arr)
        else:
            return self._parse_paddleocr(engine, image_arr)

    def _parse_rapidocr(self, engine, image_arr: np.ndarray) -> OCRResult:
        result = engine(image_arr)

        if result is None:
            return OCRResult(text="", confidence=0.0)

        # RapidOCR v2 returns RapidOCROutput with .txts, .scores, .boxes
        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)

        if not txts:
            logger.debug("RapidOCR returned empty result")
            return OCRResult(text="", confidence=0.0)

        texts: list[str] = []
        confidences: list[float] = []
        for i, txt in enumerate(txts):
            t = str(txt).strip()
            if t:
                texts.append(t)
                conf = float(scores[i]) if scores and i < len(scores) else 0.9
                confidences.append(conf)

        if not texts:
            return OCRResult(text="", confidence=0.0)

        avg_conf = sum(confidences) / max(len(confidences), 1)
        return OCRResult(text="\n".join(texts), confidence=avg_conf)

    def _parse_paddleocr(self, engine, image_arr: np.ndarray) -> OCRResult:
        raw = engine.ocr(image_arr, cls=True)

        texts: list[str] = []
        confidences: list[float] = []

        for block in raw or []:
            for line in block or []:
                if len(line) < 2:
                    continue
                data = line[1]
                if not isinstance(data, (list, tuple)) or len(data) < 2:
                    continue
                txt = str(data[0]).strip()
                conf = float(data[1])
                if txt:
                    texts.append(txt)
                    confidences.append(conf)

        if not texts:
            return OCRResult(text="", confidence=0.0)

        avg_conf = sum(confidences) / max(len(confidences), 1)
        return OCRResult(text="\n".join(texts), confidence=avg_conf)

    async def run_on_cropped_region(self, image_bytes: bytes) -> OCRResult:
        return await asyncio.to_thread(self._ocr_sync, image_bytes)
