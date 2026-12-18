"""Step 03: tools to explore and change code.

The loop from step 02 does not change at all. A coding agent becomes
useful by giving it the right tools: list files, read them, write new
ones and make precise edits to existing ones.
"""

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
}


def run_tool(name, args):
    """Run a tool and turn any failure into an error result for the model."""
    try:
        return HANDLERS[name](args), False
    except Exception as exc:  # the model should see the error and recover
        return f"Error: {exc}", True


def run_turn(client, messages, on_tool=print):
    """Let the model work until it stops calling tools. Returns the final text."""
    while True:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            tools=TOOLS,
            messages=messages,
            **REQUEST_EXTRAS,
        )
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
            output, is_error = run_tool(block.name, block.input)
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": is_error}
            )
        messages.append({"role": "user", "content": results})


def main():
    client = anthropic.Anthropic()
    messages = []
    print("tinycoder step 03. Ctrl-D to quit.")
    while True:
        try:
            user_input = input("\nyou> ")
        except EOFError:
            return
        if not user_input.strip():
            continue
        messages.append({"role": "user", "content": user_input})
        print("\nagent>", run_turn(client, messages))


if __name__ == "__main__":
    main()
