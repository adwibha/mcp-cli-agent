"""
core/claude.py — Anthropic Claude LLM service.

Wraps the Anthropic Python SDK with the interface expected by Chat:
  - chat()                  → send messages and get a response
  - add_user_message()      → append a user turn to the history list
  - add_assistant_message() → append an assistant turn to the history list
  - text_from_message()     → extract plain text from a response object
"""

from anthropic import Anthropic
from anthropic.types import Message


class Claude:
    """LLM service backed by the Anthropic API."""

    def __init__(self, model: str):
        # API key is read from ANTHROPIC_API_KEY env var automatically
        self.client = Anthropic()
        self.model = model

    def add_user_message(self, messages: list, message):
        """Append a user turn to the conversation history."""
        user_message = {
            "role": "user",
            "content": message.content if isinstance(message, Message) else message,
        }
        messages.append(user_message)

    def add_assistant_message(self, messages: list, message):
        """Append an assistant turn to the conversation history."""
        assistant_message = {
            "role": "assistant",
            "content": message.content if isinstance(message, Message) else message,
        }
        messages.append(assistant_message)

    def text_from_message(self, message: Message) -> str:
        """Extract all text blocks from a Message and join them."""
        return "\n".join(
            [block.text for block in message.content if block.type == "text"]
        )

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=[],
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ) -> Message:
        """
        Send a chat request to the Anthropic API and return the response Message.

        Supports extended thinking (Sonnet/Opus) and tool use.
        """
        params = {
            "model": self.model,
            "max_tokens": 8000,
            "messages": messages,
            "temperature": temperature,
            "stop_sequences": stop_sequences,
        }

        if thinking:
            params["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_budget,
            }

        if tools:
            params["tools"] = tools

        if system:
            params["system"] = system

        message = self.client.messages.create(**params)
        return message
