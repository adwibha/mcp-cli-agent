"""
core/cli_chat.py — CLI-aware chat agent.

Extends the base Chat class with document-retrieval (@mentions), MCP prompt
command handling (/command doc_id), and helper methods used by the CLI UI
(CliApp) to populate completions and auto-suggestions.
"""

from typing import List, Tuple
from mcp.types import Prompt, PromptMessage

from core.chat import Chat
from mcp_client import MCPClient


class CliChat(Chat):
    """
    Chat subclass that adds document retrieval and slash-command support
    for use in the interactive CLI (CliApp).
    """

    def __init__(
        self,
        doc_client: MCPClient,
        clients: dict[str, MCPClient],
        claude_service,
    ):
        super().__init__(clients=clients, claude_service=claude_service)
        # The primary MCP client used for document resources and prompts
        self.doc_client: MCPClient = doc_client

    # ── Resource helpers (used by CliApp for completions) ─────────────────────

    async def list_prompts(self) -> list[Prompt]:
        """Return all prompts exposed by the document MCP server."""
        return await self.doc_client.list_prompts()

    async def list_docs_ids(self) -> list[str]:
        """Return a list of all document IDs available in the MCP server."""
        resource_text = await self.doc_client.read_resource("docs://documents")
        return [line for line in resource_text.splitlines() if line.strip()]

    async def get_doc_content(self, doc_id: str) -> str:
        """Return the full content of a document by its ID."""
        return await self.doc_client.read_resource(f"docs://documents/{doc_id}")

    async def get_prompt(
        self, command: str, doc_id: str
    ) -> list[PromptMessage]:
        """Retrieve the messages for an MCP prompt by name and doc_id argument."""
        return await self.doc_client.get_prompt(command, {"doc_id": doc_id})

    # ── Query processing ──────────────────────────────────────────────────────

    async def _extract_resources(self, query: str) -> str:
        """
        Scan the query for @mentions and inject matching document contents.

        Example: "tell me about @report.pdf" → fetches report.pdf content
        and returns it wrapped in <document> XML tags for the LLM prompt.
        """
        # Pull all @word tokens from the query
        mentions = [word[1:] for word in query.split() if word.startswith("@")]

        doc_ids = await self.list_docs_ids()
        mentioned_docs: list[Tuple[str, str]] = []

        for doc_id in doc_ids:
            if doc_id in mentions:
                content = await self.get_doc_content(doc_id)
                mentioned_docs.append((doc_id, content))

        return "".join(
            f'\n<document id="{doc_id}">\n{content}\n</document>\n'
            for doc_id, content in mentioned_docs
        )

    async def _process_command(self, query: str) -> bool:
        """
        Handle slash-commands (e.g. /summarize deposition.md).

        Returns True if the query was a command (and was handled),
        False if it should be treated as a regular message.
        """
        if not query.startswith("/"):
            return False

        words = query.split()
        command = words[0].replace("/", "")

        # Fetch the prompt messages for this command and append them to history
        messages = await self.doc_client.get_prompt(
            command, {"doc_id": words[1]}
        )
        self.messages += convert_prompt_messages_to_message_params(messages)
        return True

    async def _process_query(self, query: str):
        """
        Override of Chat._process_query.

        Handles slash-commands, injects @mentioned document context into
        the user prompt, then appends the enriched message to history.
        """
        if await self._process_command(query):
            return

        added_resources = await self._extract_resources(query)

        # Wrap the user query with any fetched document context
        prompt = f"""
        The user has a question:
        <query>
        {query}
        </query>

        The following context may be useful in answering their question:
        <context>
        {added_resources}
        </context>

        Note the user's query might contain references to documents like "@report.docx". The "@" is only
        included as a way of mentioning the doc. The actual name of the document would be "report.docx".
        If the document content is included in this prompt, you don't need to use an additional tool to read the document.
        Answer the user's question directly and concisely. Start with the exact information they need.
        Don't refer to or mention the provided context in any way - just use it to inform your answer.
        """

        self.messages.append({"role": "user", "content": prompt})


# ── Prompt message conversion helpers ────────────────────────────────────────

def convert_prompt_message_to_message_param(
    prompt_message: "PromptMessage",
) -> dict:
    """Convert a single MCP PromptMessage to a {role, content} dict."""
    role = "user" if prompt_message.role == "user" else "assistant"
    content = prompt_message.content

    # Handle object-style content with a "type" field
    if isinstance(content, dict) or hasattr(content, "__dict__"):
        content_type = (
            content.get("type", None)
            if isinstance(content, dict)
            else getattr(content, "type", None)
        )
        if content_type == "text":
            content_text = (
                content.get("text", "")
                if isinstance(content, dict)
                else getattr(content, "text", "")
            )
            return {"role": role, "content": content_text}

    # Handle list-style content blocks
    if isinstance(content, list):
        text_blocks = []
        for item in content:
            if isinstance(item, dict) or hasattr(item, "__dict__"):
                item_type = (
                    item.get("type", None)
                    if isinstance(item, dict)
                    else getattr(item, "type", None)
                )
                if item_type == "text":
                    item_text = (
                        item.get("text", "")
                        if isinstance(item, dict)
                        else getattr(item, "text", "")
                    )
                    text_blocks.append({"type": "text", "text": item_text})

        if text_blocks:
            return {"role": role, "content": text_blocks}

    return {"role": role, "content": ""}


def convert_prompt_messages_to_message_params(
    prompt_messages: List[PromptMessage],
) -> List[dict]:
    """Convert a list of MCP PromptMessages to a list of {role, content} dicts."""
    return [
        convert_prompt_message_to_message_param(msg) for msg in prompt_messages
    ]
