"""
core/cli.py — Interactive CLI application shell.

Builds a rich prompt_toolkit-powered REPL with:
- Tab completion for /commands and @document references
- Auto-suggest (ghost text) for command arguments
- Key bindings that trigger completion on / and @
- In-memory input history
"""

from typing import List, Optional
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.auto_suggest import AutoSuggest, Suggestion
from prompt_toolkit.document import Document
from prompt_toolkit.buffer import Buffer

from core.cli_chat import CliChat


class CommandAutoSuggest(AutoSuggest):
    """
    Ghost-text auto-suggester for slash-commands.

    After typing a known /command, shows the expected argument name as grey
    ghost text (e.g. /summarize → /summarize doc_id).
    """

    def __init__(self, prompts: List):
        self.prompts = prompts
        self.prompt_dict = {prompt.name: prompt for prompt in prompts}

    def get_suggestion(
        self, buffer: Buffer, document: Document
    ) -> Optional[Suggestion]:
        text = document.text

        if not text.startswith("/"):
            return None

        parts = text[1:].split()

        # Only suggest when exactly one word has been typed (the command name)
        if len(parts) == 1:
            cmd = parts[0]
            if cmd in self.prompt_dict:
                prompt = self.prompt_dict[cmd]
                return Suggestion(f" {prompt.arguments[0].name}")

        return None


class UnifiedCompleter(Completer):
    """
    Tab-completion provider for both /commands and @document references.

    - Typing @ triggers completion with available document IDs.
    - Typing / triggers completion with available MCP prompt commands.
    - After a known /command + space, completes document IDs as the argument.
    """

    def __init__(self):
        self.prompts: List = []
        self.prompt_dict: dict = {}
        self.resources: List[str] = []

    def update_prompts(self, prompts: List):
        """Refresh the prompt list (called after connecting to the MCP server)."""
        self.prompts = prompts
        self.prompt_dict = {prompt.name: prompt for prompt in prompts}

    def update_resources(self, resources: List[str]):
        """Refresh the document ID list (called after connecting to the MCP server)."""
        self.resources = resources

    def get_completions(self, document, complete_event):
        text = document.text
        text_before_cursor = document.text_before_cursor

        # ── @mention completion ───────────────────────────────────────────────
        if "@" in text_before_cursor:
            last_at_pos = text_before_cursor.rfind("@")
            prefix = text_before_cursor[last_at_pos + 1:]

            for resource_id in self.resources:
                if resource_id.lower().startswith(prefix.lower()):
                    yield Completion(
                        resource_id,
                        start_position=-len(prefix),
                        display=resource_id,
                        display_meta="Resource",
                    )
            return

        # ── /command completion ───────────────────────────────────────────────
        if text.startswith("/"):
            parts = text[1:].split()

            # Complete the command name itself
            if len(parts) <= 1 and not text.endswith(" "):
                cmd_prefix = parts[0] if parts else ""
                for prompt in self.prompts:
                    if prompt.name.startswith(cmd_prefix):
                        yield Completion(
                            prompt.name,
                            start_position=-len(cmd_prefix),
                            display=f"/{prompt.name}",
                            display_meta=prompt.description or "",
                        )
                return

            # After command name + space, complete document IDs as argument
            if len(parts) == 1 and text.endswith(" "):
                cmd = parts[0]
                if cmd in self.prompt_dict:
                    for doc_id in self.resources:
                        yield Completion(
                            doc_id,
                            start_position=0,
                            display=doc_id,
                        )
                return

            # If the user is mid-way through typing the doc argument
            if len(parts) >= 2:
                doc_prefix = parts[-1]
                for resource in self.resources:
                    if isinstance(resource, str) and resource.lower().startswith(
                        doc_prefix.lower()
                    ):
                        yield Completion(
                            resource,
                            start_position=-len(doc_prefix),
                            display=resource,
                        )
                return


class CliApp:
    """
    The top-level interactive REPL.

    Wraps a CliChat agent with a polished prompt_toolkit session that supports
    tab completion, ghost-text suggestions, and keyboard history.
    """

    def __init__(self, agent: CliChat):
        self.agent = agent
        self.resources: List[str] = []
        self.prompts: List = []

        self.completer = UnifiedCompleter()
        self.command_autosuggester = CommandAutoSuggest([])

        # ── Key bindings ──────────────────────────────────────────────────────
        self.kb = KeyBindings()

        @self.kb.add("/")
        def _(event):
            """Insert '/' and open command completion menu."""
            buffer = event.app.current_buffer
            if buffer.document.is_cursor_at_the_end and not buffer.text:
                buffer.insert_text("/")
                buffer.start_completion(select_first=False)
            else:
                buffer.insert_text("/")

        @self.kb.add("@")
        def _(event):
            """Insert '@' and open resource completion menu."""
            buffer = event.app.current_buffer
            buffer.insert_text("@")
            if buffer.document.is_cursor_at_the_end:
                buffer.start_completion(select_first=False)

        @self.kb.add(" ")
        def _(event):
            """Insert space; open doc-arg completion after /command."""
            buffer = event.app.current_buffer
            text = buffer.text
            buffer.insert_text(" ")

            if text.startswith("/"):
                parts = text[1:].split()
                if len(parts) == 1:
                    buffer.start_completion(select_first=False)
                elif len(parts) == 2:
                    arg = parts[1]
                    if "doc" in arg.lower() or "file" in arg.lower() or "id" in arg.lower():
                        buffer.start_completion(select_first=False)

        # ── Prompt session ────────────────────────────────────────────────────
        self.history = InMemoryHistory()
        self.session = PromptSession(
            completer=self.completer,
            history=self.history,
            key_bindings=self.kb,
            style=Style.from_dict(
                {
                    "prompt": "#aaaaaa",
                    "completion-menu.completion": "bg:#222222 #ffffff",
                    "completion-menu.completion.current": "bg:#444444 #ffffff",
                }
            ),
            complete_while_typing=True,
            complete_in_thread=True,
            auto_suggest=self.command_autosuggester,
        )

    async def initialize(self):
        """Load resources and prompts from the MCP server for completions."""
        await self.refresh_resources()
        await self.refresh_prompts()

    async def refresh_resources(self):
        """Fetch document IDs from the MCP server and update the completer."""
        try:
            self.resources = await self.agent.list_docs_ids()
            self.completer.update_resources(self.resources)
        except Exception as e:
            print(f"Error refreshing resources: {e}")

    async def refresh_prompts(self):
        """Fetch available prompts from the MCP server and update completions."""
        try:
            self.prompts = await self.agent.list_prompts()
            self.completer.update_prompts(self.prompts)
            self.command_autosuggester = CommandAutoSuggest(self.prompts)
            self.session.auto_suggest = self.command_autosuggester
        except Exception as e:
            print(f"Error refreshing prompts: {e}")

    async def run(self):
        """Start the interactive REPL. Press Ctrl+C to exit."""
        while True:
            try:
                user_input = await self.session.prompt_async("> ")
                if not user_input.strip():
                    continue

                response = await self.agent.run(user_input)
                print(f"\n{response}\n")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
