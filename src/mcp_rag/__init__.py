"""mcp_rag package."""

from pathlib import Path

try:
	from dotenv import load_dotenv
except ImportError:  # pragma: no cover
	load_dotenv = None

if load_dotenv:
	load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)

__all__ = ["__version__"]

__version__ = "0.1.0"
