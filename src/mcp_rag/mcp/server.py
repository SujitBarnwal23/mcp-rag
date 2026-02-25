from __future__ import annotations

from fastmcp import FastMCP

from mcp_rag.mcp.tools import register_tools

mcp = FastMCP(name="mcp-rag")
register_tools(mcp)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
