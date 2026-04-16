"""
core/chat.py — Base chat agent.

Implements the core agentic loop: send a user message to the LLM, handle
tool-use responses by executing MCP tools, and loop until the LLM produces
a final text response.
"""

from mcp_client import MCPClient
from core.tools import ToolManager

# System prompt applied to every request regardless of provider.
# Keeps responses concise and suppresses citation/footnote verbosity.
SYSTEM_PROMPT = (
    "You are a concise assistant. Always give the shortest accurate answer. "
    "Never include citations, sources, footnotes, preamble, or elaboration. "
    "Never explain what you are doing. Just answer directly."
)


class Chat:
    """
    Base chat agent that manages conversation history and the tool-use loop.

    Subclassed by CliChat which adds document-retrieval and command handling.
    """

    def __init__(self, claude_service, clients: dict[str, MCPClient]):
        # LLM service — any of Claude, Gemini, or Perplexity
        self.claude_service = claude_service
        # Map of client_id → MCPClient for all connected MCP servers
        self.clients: dict[str, MCPClient] = clients
        # Running conversation history in {role, content} format
        self.messages: list[dict] = []

    async def _process_query(self, query: str):
        """Append the user's raw query to the conversation history."""
        self.messages.append({"role": "user", "content": query})

    async def run(self, query: str) -> str:
        """
        Run one turn of the agentic loop.

        1. Append the user query to history.
        2. Call the LLM (with available MCP tools).
        3. If the LLM requests tool use, execute the tools and loop.
        4. Return the final text response.
        """
        final_text_response = ""

        await self._process_query(query)

        while True:
            response = self.claude_service.chat(
                messages=self.messages,
                tools=await ToolManager.get_all_tools(self.clients),
                system=SYSTEM_PROMPT,
            )

            # Record the assistant's response in history
            self.claude_service.add_assistant_message(self.messages, response)

            if response.stop_reason == "tool_use":
                # Print any intermediate text the model produced before calling tools
                print(self.claude_service.text_from_message(response))

                # Execute each requested tool via the appropriate MCP client
                tool_result_parts = await ToolManager.execute_tool_requests(
                    self.clients, response
                )

                # Feed the tool results back as a user message and loop
                self.claude_service.add_user_message(
                    self.messages, tool_result_parts
                )
            else:
                # No more tool calls — extract and return the final answer
                final_text_response = self.claude_service.text_from_message(response)
                break

        return final_text_response
