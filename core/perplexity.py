"""
core/perplexity.py — Perplexity LLM service.

Wraps the Perplexity API (OpenAI-compatible) with the same interface as
Claude and Gemini so Chat can use any provider interchangeably. API key is
read from the PERPLEXITY_API_KEY environment variable.

Supported models: sonar, sonar-pro, sonar-reasoning, sonar-reasoning-pro
"""

import os
from openai import OpenAI


class Perplexity:
    """LLM service backed by the Perplexity API (OpenAI-compatible endpoint)."""

    def __init__(self, model: str):
        self.client = OpenAI(
            api_key=os.environ["PERPLEXITY_API_KEY"],
            base_url="https://api.perplexity.ai",
        )
        self.model_name = model

    def add_user_message(self, messages: list, message):
        """Append a user turn to the conversation history."""
        if isinstance(message, list):
            # Flatten tool-result parts into a single text string
            parts = [
                str(part.get("content", "")) if isinstance(part, dict) else str(part)
                for part in message
            ]
            messages.append({"role": "user", "content": " ".join(parts)})
        else:
            messages.append({"role": "user", "content": str(message)})

    def add_assistant_message(self, messages: list, message):
        """Append an assistant turn to the conversation history."""
        text = self.text_from_message(message)
        messages.append({"role": "assistant", "content": text})

    def text_from_message(self, message) -> str:
        """Extract plain text from an OpenAI ChatCompletion response."""
        try:
            return message.choices[0].message.content or ""
        except Exception:
            return ""

    def _convert_tools(self, tools: list) -> list:
        """Convert MCP-style tool dicts to OpenAI function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            }
            for t in tools
        ]

    def chat(
        self,
        messages: list,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ):
        """
        Send a chat request to the Perplexity API and return the response.

        Prepends the system prompt as a system message if provided.
        Attaches a synthetic stop_reason attribute so Chat's agentic loop works
        identically across all providers.
        """
        all_messages = []

        # Perplexity accepts system messages at the start of the conversation
        if system:
            all_messages.append({"role": "system", "content": system})

        all_messages.extend(messages)

        params = {
            "model": self.model_name,
            "messages": all_messages,
            "temperature": temperature,
            "max_tokens": 8000,
        }

        if stop_sequences:
            params["stop"] = stop_sequences

        if tools:
            converted = self._convert_tools(tools)
            if converted:
                params["tools"] = converted

        response = self.client.chat.completions.create(**params)

        # Normalise finish_reason to the stop_reason convention used by Chat
        finish_reason = response.choices[0].finish_reason
        response.stop_reason = "tool_use" if finish_reason == "tool_calls" else "end_turn"

        return response
