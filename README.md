# mcp-rag

Production-oriented document ingestion to RAG-ready Markdown with dual interfaces: **MCP Protocol** and **REST API**.
<!-- verified git identity -->

This repository includes:
- A reusable `GeminiClient` (`gemini_client.py`) for text-only Gemini REST usage.
- A **FastMCP server** exposing `document_ingest_to_markdown` tool via MCP protocol.
- A **REST API** exposing `POST /v1/mcp/rag` endpoint with the same ingestion pipeline.

## Project structure

```text
.
├── gemini_client.py
├── pyproject.toml
└── src/
		└── mcp_rag/
				├── config.py
				├── metrics.py
        ├── api/
        │   ├── app.py
        │   └── schemas.py
        ├── ingestion/
        │   ├── docling_adapter.py
        │   ├── image_registry.py
        │   ├── ocr.py
        │   ├── pipeline.py
        │   ├── types.py
        │   └── utils.py
        ├── mcp/
        │   ├── server.py
        │   └── tools/
        │       └── document_ingest.py
- Native/runtime dependencies required by Docling and PaddleOCR

Set API key in `.env`:

```env
GEMINI_API_KEY="your_api_key_here"
```

Or set it directly in PowerShell:

```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

Install dependencies:

```powershell
pip install -e .
```

**Note:** For scanned document support, PyMuPDF is required to render PDF pages when Docling doesn't provide page images. It's included in dependencies.

For testing the REST API, also install:

```powershell
pip install requests
```

## Run FastMCP server (MCP Protocol)

```powershell
mcp-rag-server
```

## Run REST API Server

```powershell
mcp-rag-api
```

The API will be available at `http://localhost:8000`
- Health check: `GET http://localhost:8000/health`
- API docs: `http://localhost:8000/docs` (Swagger UI)

### REST API Usage

**Endpoint:** `POST /v1/mcp/rag`

**Request:**
```json
{
  "file_path": "C:\\path\\to\\document.pdf",
  "ocr_confidence_threshold": 0.7,
  "ocr_concurrency": 12,
  "vision_concurrency": 3,
  "vision_model": "gemini-2.5-flash"
}
```

**Response:**
```json
{
  "markdown": "## Page 1\n\nDocument content...",
  "metrics": {
    "pages_total": 10,
    "pages_processed": 10,
    "text_blocks": 150,
    "ocr_blocks": 5,
    "images_total": 8,
    "images_decorative": 3,
    "images_semantic": 5,
    "vision_calls": 5,
    "vision_dedup_hits": 0,
    "tables_total": 3,
    "tables_from_docling": 3,
    "tables_from_image": 0,
    "processing_time_ms": 45230
  }
}
```

**cURL example:**
```powershell
curl -X POST "http://localhost:8000/v1/mcp/rag" `
  -H "Content-Type: application/json" `
  -d '{\"file_path\":\"C:\\\\docs\\\\sample.pdf\",\"ocr_confidence_threshold\":0.7}'
```

## MCP Tool: `document_ingest_to_markdown`

### Input formats
- PDF (digital + scanned)
- DOCX
- PPTX
- XLS/XLSX
- TIFF/PNG/JPG
- TXT

### Return shape

```json
{
	"markdown": "<final assembled markdown>",
	"metrics": {
		"pages_total": 0,
		"pages_processed": 0,
		"text_blocks": 0,
		"ocr_blocks": 0,
		"images_total": 0,
		"images_decorative": 0,
		"images_semantic": 0,
		"vision_calls": 0,
		"vision_dedup_hits": 0,
		"tables_total": 0,
		"tables_from_docling": 0,
		"tables_from_image": 0,
		"processing_time_ms": 0
	}
}
```

### Pipeline behavior
- Docling is primary parser.
- Processing is page-by-page with **fault tolerance** - failed pages are skipped with placeholder text.
- **Scanned page detection**: If Docling extracts no text blocks from a page but a page image exists, the system treats it as a scanned document and runs OCR on the full page image as a fallback (tracked in `scanned_pages` metric).
- Initial markdown skeleton is emitted first with placeholders (`[TABLE:{id}]`, `[FIGURE:{id}]`).
- OCR is selective and crop-only for normal text blocks, with graceful fallback on errors.
- Vision is restricted to semantic explanation of charts/diagrams only, with retry logic.
- Image perceptual hashing deduplicates repeated visual content.
- Bounded async concurrency is used for OCR and Vision operations.
- **Memory failures** (e.g., `std::bad_alloc` during preprocessing) are caught and logged - processing continues.

### Metrics

The response includes comprehensive metrics:
- `pages_total` / `pages_processed` / `pages_failed` - page-level status
- `scanned_pages` - pages where Docling found no text blocks, triggering fallback full-page OCR
- `text_blocks` - normal text blocks extracted by Docling
- `ocr_blocks` / `ocr_errors` - OCR usage and failures
- `vision_calls` / `vision_errors` / `vision_dedup_hits` - Vision API usage
- `tables_from_docling` / `tables_from_image` - table extraction sources
- `processing_time_ms` - total elapsed time

## Testing

### Test the REST API

```powershell
python test_api_client.py "C:\path\to\document.pdf"
```

This will:
- Validate API health
- Send the document for ingestion
- Display metrics
- Save the markdown output as `document.md`

### Test via MCP Protocol

Connect your MCP client (e.g., Claude Desktop, Cline) to `mcp-rag-server` and invoke the `document_ingest_to_markdown` tool.

## Legacy Gemini client usage

```powershell
python gemini_client.py "Explain retrieval-augmented generation in 3 bullet points"
```
