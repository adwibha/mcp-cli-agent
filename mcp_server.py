"""
mcp_server.py — MCP document server.

Exposes a small in-memory document store over the MCP protocol using FastMCP.
Provides two tools (read/edit), two resources (list/get), and two prompts
(rewrite as markdown, summarize) that the LLM can invoke via tool use.
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("DocumentMCP", log_level="ERROR")

# ── In-memory document store ──────────────────────────────────────────────────
# Each key is a document ID; values are the document contents.
# Extend this dict to add new documents to the system.
docs = {
    "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
    "report.pdf": "The report details the state of a 20m condenser tower.",
    "financials.docx": "These financials outline the project's budget and expenditures.",
    "outlook.pdf": "This document presents the projected future performance of the system.",
    "plan.md": "The plan outlines the steps for the project's implementation.",
    "spec.txt": "These specifications define the technical requirements for the equipment.",
}


# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool()
def read_doc(doc_id: str) -> str:
    """Read the contents of a document by its ID."""
    if doc_id not in docs:
        return f"Error: document '{doc_id}' not found. Available docs: {list(docs.keys())}"
    return docs[doc_id]


@mcp.tool()
def edit_doc(doc_id: str, new_content: str) -> str:
    """Edit (overwrite) the contents of a document by its ID."""
    if doc_id not in docs:
        return f"Error: document '{doc_id}' not found. Available docs: {list(docs.keys())}"
    docs[doc_id] = new_content
    return f"Document '{doc_id}' updated successfully."


# ── Resources ─────────────────────────────────────────────────────────────────

@mcp.resource("docs://documents")
def list_docs() -> str:
    """Return a newline-separated list of all document IDs."""
    return "\n".join(docs.keys())


@mcp.resource("docs://documents/{doc_id}")
def get_doc(doc_id: str) -> str:
    """Return the full contents of a specific document."""
    if doc_id not in docs:
        return f"Error: document '{doc_id}' not found."
    return docs[doc_id]


# ── Prompts ───────────────────────────────────────────────────────────────────

@mcp.prompt()
def rewrite_as_markdown(doc_id: str) -> str:
    """Prompt to rewrite a document in clean, well-structured markdown format."""
    content = docs.get(doc_id, f"Document '{doc_id}' not found.")
    return (
        f"Rewrite the following document content in clean, well-structured markdown format.\n"
        f"Use appropriate headings, bullet points, and formatting.\n\n"
        f"Document ID: {doc_id}\n"
        f"Content:\n{content}"
    )


@mcp.prompt()
def summarize(doc_id: str) -> str:
    """Prompt to produce a concise one-paragraph summary of a document."""
    content = docs.get(doc_id, f"Document '{doc_id}' not found.")
    return (
        f"Provide a concise one-paragraph summary of the following document.\n\n"
        f"Document ID: {doc_id}\n"
        f"Content:\n{content}"
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
