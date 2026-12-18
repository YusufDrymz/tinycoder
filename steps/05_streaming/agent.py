"""Step 05: streaming.

Until now we waited for the whole reply before printing anything. On a
long answer that is many seconds of a blank screen. Streaming prints the
text as the model writes it. The SDK still assembles the full message for
us, so the rest of the loop does not change.
"""

import subprocess
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"
REQUEST_EXTRAS = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv"}
MAX_LISTED = 500


def read_file(path):
    return Path(path).read_text()


def list_files(path="."):
    """List files under path, skipping noisy directories."""
    root = Path(path)
    found = []
    for p in sorted(root.rglob("*")):
        if any(part in IGNORED_DIRS for part in p.relative_to(root).parts):
            continue
        if p.is_file():
            found.append(str(p.relative_to(root)))
        if len(found) >= MAX_LISTED:
            found.append(f"... truncated at {MAX_LISTED} files")
            break
    return "\n".join(found) or "(no files)"


def write_file(path, content):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Wrote {len(content)} characters to {path}"


BASH_TIMEOUT = 120  # seconds
MAX_OUTPUT = 20_000  # characters; long outputs flood the context window


def bash(command):
    proc = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=BASH_TIMEOUT)
    output = proc.stdout + proc.stderr
    if len(output) > MAX_OUTPUT:
        output = output[:MAX_OUTPUT] + f"\n... truncated ({len(output)} characters total)"
    return f"exit code {proc.returncode}\n{output}"


def edit_file(path, old_text, new_text):
    """Replace old_text with new_text. old_text must appear exactly once,
    so the model cannot accidentally change the wrong place."""
    p = Path(path)
    text = p.read_text()
    count = text.count(old_text)
    if count == 0:
        raise ValueError("old_text not found. Read the file again and copy the text exactly.")
    if count > 1:
        raise ValueError(f"old_text appears {count} times. Include more surrounding lines to make it unique.")
    p.write_text(text.replace(old_text, new_text, 1))
    return f"Edited {path}"


# What the model sees: a name, a description and a JSON schema for the input.
TOOLS = [
    {
        "name": "read_file",
        "description": "Read a text file and return its contents. Use a path relative to the working directory.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path"}},
            "required": ["path"],
        },
    },
    {
        "name": "bash",
        "description": "Run a shell command in the working directory and return its exit code and output. "
        "Use it to run tests, search code (grep) and use git. Commands time out after 120 seconds.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "list_files",
        "description": "List files recursively under a directory (default: the working directory).",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Directory, default '.'"}},
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a file with the given content. Prefer edit_file for small changes.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact snippet in a file. old_text must match exactly once; read the file first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
]

# What we run: the Python function behind each tool name.
HANDLERS = {
    "read_file": lambda args: read_file(args["path"]),
    "list_files": lambda args: list_files(args.get("path", ".")),
    "write_file": lambda args: write_file(args["path"], args["content"]),
    "edit_file": lambda args: edit_file(args["path"], args["old_text"], args["new_text"]),
    "bash": lambda args: bash(args["command"]),
}

# Tools that change the machine need the user's approval.
NEEDS_APPROVAL = {"bash", "write_file", "edit_file"}


class Approver:
    """Asks the user before risky tool calls. Answering 'a' trusts that tool
    for the rest of the session."""

    def __init__(self, ask=input):
        self.ask = ask
        self.always = set()

    def check(self, name, args):
        """Return None if allowed, otherwise the reason it was refused."""
        if name not in NEEDS_APPROVAL or name in self.always:
            return None
        answer = self.ask(f"  allow {name} {args}? [y]es / [n]o / [a]lways: ").strip().lower()
        if answer in ("y", "yes"):
            return None
        if answer in ("a", "always"):
            self.always.add(name)
            return None
        return "The user declined this tool call. Ask them what to do instead."


def run_tool(name, args):
    """Run a tool and turn any failure into an error result for the model."""
    try:
        return HANDLERS[name](args), False
    except Exception as exc:  # the model should see the error and recover
        return f"Error: {exc}", True


def print_live(chunk):
    print(chunk, end="", flush=True)


def run_turn(client, messages, approver, on_tool=print, on_text=print_live):
    """Let the model work until it stops calling tools. Text is streamed
    through on_text as it arrives; the final text is also returned."""
    while True:
        # Streaming also lets us raise max_tokens: a long non-streaming
        # request can hit an HTTP timeout, a stream cannot.
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=64000,
            tools=TOOLS,
            messages=messages,
            **REQUEST_EXTRAS,
        ) as stream:
            for chunk in stream.text_stream:
                on_text(chunk)
            response = stream.get_final_message()
        on_text("\n")
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            return "[the model declined this request]"
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        # The model may ask for several tools at once. Every result goes back
        # in ONE user message, each matched to its request by tool_use_id.
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            on_tool(f"  [tool] {block.name}({block.input})")
            refusal = approver.check(block.name, block.input)
            if refusal:
                output, is_error = refusal, True
            else:
                output, is_error = run_tool(block.name, block.input)
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": is_error}
            )
        messages.append({"role": "user", "content": results})


def main():
    client = anthropic.Anthropic()
    messages = []
    approver = Approver()
    print("tinycoder step 05. Ctrl-D to quit.")
    while True:
        try:
            user_input = input("\nyou> ")
        except EOFError:
            return
        if not user_input.strip():
            continue
        messages.append({"role": "user", "content": user_input})
        print("\nagent> ", end="")
        run_turn(client, messages, approver)


if __name__ == "__main__":
    main()
