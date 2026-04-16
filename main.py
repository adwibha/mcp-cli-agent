"""
main.py — Entry point for MCP Chat.

Reads LLM_PROVIDER from .env and bootstraps the CLI application with the
selected provider (Anthropic, Gemini, or Perplexity). Connects to the
built-in MCP document server and any additional servers passed as CLI args.
"""

import asyncio
import sys
import os
from dotenv import load_dotenv
from contextlib import AsyncExitStack

from mcp_client import MCPClient
from core.claude import Claude
from core.gemini import Gemini
from core.perplexity import Perplexity

from core.cli_chat import CliChat
from core.cli import CliApp

load_dotenv()

# ── Provider selection ────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").lower()
assert LLM_PROVIDER in ("anthropic", "gemini", "perplexity"), (
    "Error: LLM_PROVIDER must be 'anthropic', 'gemini', or 'perplexity'. Update .env"
)


def build_llm_service():
    """Factory that instantiates the correct LLM service based on LLM_PROVIDER."""
    if LLM_PROVIDER == "anthropic":
        model = os.getenv("CLAUDE_MODEL", "")
        assert model, "Error: CLAUDE_MODEL cannot be empty. Update .env"
        assert os.getenv("ANTHROPIC_API_KEY"), "Error: ANTHROPIC_API_KEY cannot be empty. Update .env"
        return Claude(model=model)

    if LLM_PROVIDER == "gemini":
        model = os.getenv("GEMINI_MODEL", "")
        assert model, "Error: GEMINI_MODEL cannot be empty. Update .env"
        assert os.getenv("GEMINI_API_KEY"), "Error: GEMINI_API_KEY cannot be empty. Update .env"
        return Gemini(model=model)

    # Perplexity (default)
    model = os.getenv("PERPLEXITY_MODEL", "")
    assert model, "Error: PERPLEXITY_MODEL cannot be empty. Update .env"
    assert os.getenv("PERPLEXITY_API_KEY"), "Error: PERPLEXITY_API_KEY cannot be empty. Update .env"
    return Perplexity(model=model)


async def main():
    llm_service = build_llm_service()
    print(f"Using provider: {LLM_PROVIDER}")

    # Additional MCP servers can be passed as positional CLI arguments
    server_scripts = sys.argv[1:]
    clients = {}

    # Determine whether to launch the MCP server via uv or plain Python
    command, args = (
        ("uv", ["run", "mcp_server.py"])
        if os.getenv("USE_UV", "0") == "1"
        else ("python", ["mcp_server.py"])
    )

    async with AsyncExitStack() as stack:
        # Always connect the built-in document MCP server
        doc_client = await stack.enter_async_context(
            MCPClient(command=command, args=args)
        )
        clients["doc_client"] = doc_client

        # Connect any extra MCP servers provided on the command line
        for i, server_script in enumerate(server_scripts):
            client_id = f"client_{i}_{server_script}"
            client = await stack.enter_async_context(
                MCPClient(command="uv", args=["run", server_script])
            )
            clients[client_id] = client

        chat = CliChat(
            doc_client=doc_client,
            clients=clients,
            claude_service=llm_service,
        )

        cli = CliApp(chat)
        await cli.initialize()
        await cli.run()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
