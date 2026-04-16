"""
core/gemini.py — Google Gemini LLM service.

Wraps the google-genai SDK with the same interface as Claude and Perplexity
so Chat can use any provider interchangeably. API key is read from the
GEMINI_API_KEY environment variable.
"""

import os
from google import genai
from google.genai import types


class Gemini:
    """LLM service backed by the Google Gemini API (google-genai SDK)."""

    def __init__(self, model: str):
        # Configure the SDK with the API key from the environment
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model_name = model

    def add_user_message(self, messages: list, message):
        """Append a user turn to the conversation history."""
        if isinstance(message, list):
            # Flatten tool-result parts into a single text string
            text = " ".join(
                part.get("content", "") if isinstance(part, dict) else str(part)
                for part in message
            )
            messages.append({"role": "user", "parts": [{"text": text}]})
        else:
            messages.append({"role": "user", "parts": [{"text": str(message)}]})

    def add_assistant_message(self, messages: list, message):
        """Append a model turn to the conversation history."""
        text = self.text_from_message(message) if hasattr(message, "_gemini_response") else str(message)
        messages.append({"role": "model", "parts": [{"text": text}]})

    def text_from_message(self, message) -> str:
        """Extract plain text from a Gemini GenerateContentResponse."""
        try:
            return message.text
        except Exception:
            return ""

    def _convert_tools(self, tools: list) -> list[types.FunctionDeclaration]:
        """Convert MCP-style tool dicts to Gemini FunctionDeclaration objects."""
        return [
            types.FunctionDeclaration(
                name=t["name"],
                description=t.get("description", ""),
                parameters=t.get("input_schema", {}),
            )
            for t in tools
        ]

    def _build_contents(self, messages: list) -> list[types.Content]:
        """Convert the conversation history to a list of Gemini Content objects."""
        contents = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant":
                role = "model"  # Gemini uses "model" instead of "assistant"

            content = msg.get("content") or msg.get("parts", "")

            if isinstance(content, str):
                parts = [types.Part(text=content)]
            elif isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict):
                        btype = block.get("type", "")
                        if btype == "text":
                            parts.append(types.Part(text=block.get("text", "")))
                        elif btype == "tool_result":
                            parts.append(types.Part(text=str(block.get("content", ""))))
                        # Skip tool_use blocks — already recorded as model turns
                    else:
                        parts.append(types.Part(text=str(block)))
                if not parts:
                    parts = [types.Part(text="")]
            else:
                parts = [types.Part(text=str(content))]

            contents.append(types.Content(role=role, parts=parts))
        return contents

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
        Send a chat request to the Gemini API and return the response.

        Attaches a synthetic stop_reason attribute ("end_turn" or "tool_use")
        so the Chat agentic loop works identically across all providers.
        """
        config_kwargs: dict = {
            "temperature": temperature,
            "max_output_tokens": 8000,
        }
        if stop_sequences:
            config_kwargs["stop_sequences"] = stop_sequences
        if system:
            config_kwargs["system_instruction"] = system
        if tools:
            config_kwargs["tools"] = [
                types.Tool(function_declarations=self._convert_tools(tools))
            ]

        config = types.GenerateContentConfig(**config_kwargs)
        contents = self._build_contents(messages)

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )

        # Attach stop_reason so the Chat loop can detect tool calls uniformly
        response.stop_reason = "end_turn"
        try:
            for part in response.candidates[0].content.parts:
                if part.function_call and part.function_call.name:
                    response.stop_reason = "tool_use"
                    break
        except Exception:
            pass

        return response
