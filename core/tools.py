"""
core/tools.py — MCP tool management utilities.

Provides ToolManager, a helper class for aggregating tools from all connected
MCP clients and dispatching tool-use requests from the LLM to the correct client.
"""

import json
from typing import Optional, Literal, List
from mcp.types import CallToolResult, Tool, TextContent
from mcp_client import MCPClient


class ToolManager:
    """Static utilities for discovering and executing MCP tools."""

    @classmethod
    async def get_all_tools(cls, clients: dict[str, MCPClient]) -> list[Tool]:
        """
        Aggregate tools from all connected MCP clients.

        Returns a flat list of tool dicts in the format expected by LLM APIs
        (name, description, input_schema).
        """
        tools = []
        for client in clients.values():
            tool_models = await client.list_tools()
            tools += [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.inputSchema,
                }
                for t in tool_models
            ]
        return tools

    @classmethod
    async def _find_client_with_tool(
        cls, clients: list[MCPClient], tool_name: str
    ) -> Optional[MCPClient]:
        """Return the first MCP client that exposes the named tool, or None."""
        for client in clients:
            tools = await client.list_tools()
            if any(t.name == tool_name for t in tools):
                return client
        return None

    @classmethod
    def _build_tool_result_part(
        cls,
        tool_use_id: str,
        text: str,
        status: Literal["success"] | Literal["error"],
    ) -> dict:
        """Build a tool-result message part compatible with the LLM's expected format."""
        return {
            "tool_use_id": tool_use_id,
            "type": "tool_result",
            "content": text,
            "is_error": status == "error",
        }

    @classmethod
    async def execute_tool_requests(
        cls, clients: dict[str, MCPClient], message
    ) -> List[dict]:
        """
        Execute all tool-use requests in an LLM response message.

        Iterates over tool_use blocks, routes each to the correct MCP client,
        and returns a list of tool-result parts to be fed back to the LLM.
        """
        # Extract all tool-use blocks from the response
        tool_requests = [
            block for block in message.content if block.type == "tool_use"
        ]
        tool_result_blocks: list[dict] = []

        for tool_request in tool_requests:
            tool_use_id = tool_request.id
            tool_name = tool_request.name
            tool_input = tool_request.input

            # Find which MCP client owns this tool
            client = await cls._find_client_with_tool(
                list(clients.values()), tool_name
            )

            if not client:
                tool_result_blocks.append(
                    cls._build_tool_result_part(
                        tool_use_id, "Could not find that tool", "error"
                    )
                )
                continue

            try:
                tool_output: CallToolResult | None = await client.call_tool(
                    tool_name, tool_input
                )
                # Extract text content items from the tool result
                items = tool_output.content if tool_output else []
                content_list = [
                    item.text for item in items if isinstance(item, TextContent)
                ]
                content_json = json.dumps(content_list)
                status = "error" if tool_output and tool_output.isError else "success"
                tool_result_blocks.append(
                    cls._build_tool_result_part(tool_use_id, content_json, status)
                )
            except Exception as e:
                error_message = f"Error executing tool '{tool_name}': {e}"
                print(error_message)
                tool_result_blocks.append(
                    cls._build_tool_result_part(
                        tool_use_id,
                        json.dumps({"error": error_message}),
                        "error",
                    )
                )

        return tool_result_blocks
