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
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        timeout: int = 90,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Missing API key. Set GEMINI_API_KEY or pass api_key.")
        self.model = model
        self.timeout = timeout
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    def explain_chart_or_diagram(self, image_bytes: bytes) -> str:
        prompt = (
            "You are analyzing a chart or diagram cropped from a business document. "
            "Return concise markdown with two sections: '\n\n**What is measured**' and '\n\n**Key trends**'. "
            "Do not do OCR transcription. Focus on semantic interpretation only."
        )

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
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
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
