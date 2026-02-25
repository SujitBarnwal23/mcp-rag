from mcp_rag.mcp.tools.document_ingest import register_document_ingest_tool


def register_tools(mcp):
    register_document_ingest_tool(mcp)


__all__ = ["register_tools", "register_document_ingest_tool"]
