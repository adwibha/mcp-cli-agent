"""
mcp_client.py — MCP client wrapper.

Wraps the MCP ClientSession to provide a clean async interface for listing
tools, calling tools, listing prompts, getting prompts, and reading resources
from a connected MCP server process over stdio.
"""

import sys
import asyncio
from typing import Optional, Any
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client


class MCPClient:
    """
    Manages a connection to a single MCP server subprocess.

    Usage (async context manager):
        async with MCPClient(command="uv", args=["run", "mcp_server.py"]) as client:
            tools = await client.list_tools()
    """

    def __init__(
        self,
        command: str,
        args: list[str],
        env: Optional[dict] = None,
    ):
        self._command = command
        self._args = args
        self._env = env
        self._session: Optional[ClientSession] = None
        self._exit_stack: AsyncExitStack = AsyncExitStack()

    async def connect(self):
        """Launch the MCP server subprocess and initialise the client session."""
        server_params = StdioServerParameters(
            command=self._command,
            args=self._args,
            env=self._env,
        )
        stdio_transport = await self._exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        _stdio, _write = stdio_transport
        self._session = await self._exit_stack.enter_async_context(
            ClientSession(_stdio, _write)
        )
        await self._session.initialize()

    def session(self) -> ClientSession:
        """Return the active session, raising if not yet connected."""
        if self._session is None:
            raise ConnectionError(
                "Client session not initialized. Call connect() or use as async context manager."
            )
        return self._session

    # ── Tool methods ──────────────────────────────────────────────────────────

    async def list_tools(self) -> list[types.Tool]:
        """Return a list of tools exposed by the MCP server."""
        result = await self.session().list_tools()
        return result.tools

    async def call_tool(
        self, tool_name: str, tool_input: dict
    ) -> types.CallToolResult | None:
        """Execute a named tool with the given input and return the result."""
        result = await self.session().call_tool(tool_name, tool_input)
        return result

    # ── Prompt methods ────────────────────────────────────────────────────────

    async def list_prompts(self) -> list[types.Prompt]:
        """Return a list of prompts defined by the MCP server."""
        result = await self.session().list_prompts()
        return result.prompts

    async def get_prompt(self, prompt_name: str, args: dict[str, str]):
        """Retrieve the messages for a specific prompt by name and arguments."""
        result = await self.session().get_prompt(prompt_name, args)
        return result.messages

    # ── Resource methods ──────────────────────────────────────────────────────

    async def read_resource(self, uri: str) -> Any:
        """Read a resource by URI and return its text contents as a string."""
        result = await self.session().read_resource(uri)
        contents = [item.text for item in result.contents if hasattr(item, "text")]
        return "\n".join(contents) if contents else ""

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def cleanup(self):
        """Close the session and shut down the server subprocess."""
        await self._exit_stack.aclose()
        self._session = None

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.cleanup()


# ── Standalone test ───────────────────────────────────────────────────────────
async def main():
    """Quick smoke-test: connect to the local MCP server and exit cleanly."""
    async with MCPClient(
        # If using Python without uv, update command to 'python' and remove "run" from args.
        command="uv",
        args=["run", "mcp_server.py"],
    ) as _client:
        pass


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
