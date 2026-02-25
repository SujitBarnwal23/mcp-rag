from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

if load_dotenv:
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)


class GeminiVisionClient:
    """Gemini Vision API client.

    When no API key is available the client is created in *no-op* mode:
    all public methods return an empty string immediately so the rest of
    the pipeline can run without errors.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        timeout: int = 90,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.enabled = bool(self.api_key)
        self.model = model
        self.timeout = timeout
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    # ── Private helper ────────────────────────────────────────

    def _call_gemini(
        self,
        prompt: str,
        image_bytes: bytes,
        max_tokens: int = 512,
    ) -> str:
        """Low-level call shared by all public methods."""
        if not self.enabled:
            return ""

        body: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": base64.b64encode(image_bytes).decode("utf-8"),
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": max_tokens},
        }

        endpoint = f"{self.base_url}/models/{self.model}:generateContent"
        url = f"{endpoint}?{urllib.parse.urlencode({'key': self.api_key})}"

        request = urllib.request.Request(
            url=url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response_json = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            error_body = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API HTTP {err.code}: {error_body}") from err
        except urllib.error.URLError as err:
            raise RuntimeError(f"Network error calling Gemini API: {err}") from err

        candidates = response_json.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        texts = [p.get("text", "") for p in parts if isinstance(p, dict)]
        return "\n".join(part for part in texts if part).strip()

    # ── Public methods ────────────────────────────────────────

    def explain_chart_or_diagram(self, image_bytes: bytes) -> str:
        """Semantic interpretation of a chart / diagram with spatial layout."""
        prompt = (
            "You are analyzing a chart or diagram cropped from a business document.\n"
            "Return concise markdown with the following sections:\n\n"
            "**Bounding Boxes**: Describe the spatial layout of the chart — where the title, "
            "axes, legend, and key data elements are located (e.g. top-left, bottom-right, "
            "center).  If you can identify specific regions, give approximate relative "
            "coordinates as [top, left, bottom, right] on a 0-1000 scale.\n\n"
            "**What is measured**: What data, metrics or KPIs the chart displays.\n\n"
            "**Key trends**: The main takeaways and notable data points.\n\n"
            "Focus on semantic interpretation with spatial awareness.  "
            "Do not do full OCR transcription of surrounding text."
        )
        return self._call_gemini(prompt, image_bytes, max_tokens=1024)

    def extract_table_markdown(self, image_bytes: bytes) -> str:
        """Extract a table from an image as a properly structured markdown table."""
        prompt = (
            "Extract the table from this image as a properly formatted markdown table.\n\n"
            "Rules:\n"
            "- Preserve the EXACT row and column structure as shown in the image.\n"
            "- Use | for column separators and --- for the header separator row.\n"
            "- If there are merged cells or spanning headers, represent them as separate rows.\n"
            "- Keep all numerical values, currency symbols, and units exactly as shown.\n"
            "- Preserve alignment (numbers right-aligned conceptually, text left-aligned).\n"
            "- If the table has sub-headers or grouped rows, keep the hierarchy clear.\n"
            "- Return ONLY the markdown table — no explanations, preamble, or commentary."
        )
        return self._call_gemini(prompt, image_bytes, max_tokens=4096)

    def extract_page_structured_markdown(self, image_bytes: bytes) -> str:
        """Extract full page content as structured markdown, preserving tables."""
        prompt = (
            "Extract ALL text content from this document page image as clean, structured markdown.\n\n"
            "CRITICAL RULES:\n"
            "1. **Tables** — If the page contains ANY tables, you MUST format them as proper "
            "markdown tables with | column separators and --- header separator rows.  "
            "Preserve the EXACT row and column structure.  Keep all numbers, currency "
            "symbols and units exactly as shown.\n"
            "2. **Headings** — Use ## or ### for section headings.\n"
            "3. **Paragraphs** — Output regular text as plain paragraphs.\n"
            "4. **Lists** — Use - for bullet points, 1. for numbered lists.\n"
            "5. **Reading order** — Follow top-to-bottom, left-to-right reading order.\n"
            "6. **No commentary** — Do NOT add any explanations, notes, or preamble about "
            "the extraction. Return ONLY the structured markdown content.\n"
            "7. **Charts / Figures** — If the page contains a chart or figure instead of "
            "a table, write 'Chart' or 'Figure' as a placeholder."
        )
        return self._call_gemini(prompt, image_bytes, max_tokens=8192)
