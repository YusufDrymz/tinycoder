"""Step 11: a sandbox.

Approval (step 04) depends on a human reading every command, and humans
get tired and press "always". So we add limits that hold even when the
user approves everything:

1. File tools only work inside the workspace (the start directory).
2. Shell commands run without secrets in their environment.
3. Where the OS offers it, shell commands run in an OS sandbox that can
   write only to the workspace and the temp directory: sandbox-exec on
   macOS, bubblewrap (bwrap) on Linux.

None of this is perfect. A real product would run the agent in a
container or VM. But each layer turns a class of accidents into an error
message the model can read.
"""

import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"
REQUEST_EXTRAS = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


WORKSPACE = Path.cwd().resolve()

SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def safe_path(path):
    """Resolve path (following symlinks) and refuse anything outside the workspace."""
    resolved = (WORKSPACE / path).resolve()
    if not resolved.is_relative_to(WORKSPACE):
        raise PermissionError(f"{path} is outside the workspace {WORKSPACE}")
    return resolved


def clean_env():
    """The environment for shell commands, minus anything that looks secret."""
    return {k: v for k, v in os.environ.items() if not any(m in k.upper() for m in SECRET_MARKERS)}


MACOS_PROFILE = """(version 1)
(allow default)
(deny file-write*)
(allow file-write* (subpath "{workspace}") (subpath "{tmp}") (subpath "/private/var/folders") (literal "/dev/null"))"""


def sandboxed(command):
    """Wrap a shell command in the OS sandbox, if there is one."""
    tmp = str(Path(tempfile.gettempdir()).resolve())
    if platform.system() == "Darwin" and shutil.which("sandbox-exec"):
        profile = MACOS_PROFILE.format(workspace=WORKSPACE, tmp=tmp)
        return ["sandbox-exec", "-p", profile, "/bin/sh", "-c", command]
    if platform.system() == "Linux" and shutil.which("bwrap"):
        return [
            "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
            "--bind", str(WORKSPACE), str(WORKSPACE), "--bind", tmp, tmp,
            "--chdir", str(WORKSPACE), "/bin/sh", "-c", command,
        ]
    return ["/bin/sh", "-c", command]  # no OS sandbox available


IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv"}
MAX_LISTED = 500


def read_file(path):
    return safe_path(path).read_text()


def list_files(path="."):
    """List files under path, skipping noisy directories."""
    root = safe_path(path)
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
    p = safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Wrote {len(content)} characters to {path}"


# USD per million tokens for claude-opus-5-5. Check current prices at
# https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00}


class CostTracker:
    """Adds up token usage across every model call in the session."""

    def __init__(self):
        self.tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        self.last_prompt_tokens = 0  # size of the most recent request

    def add(self, usage):
        # input_tokens is only the part NOT served from cache.
        self.tokens["input"] += usage.input_tokens
        self.tokens["output"] += usage.output_tokens
        self.tokens["cache_read"] += usage.cache_read_input_tokens or 0
        self.tokens["cache_write"] += usage.cache_creation_input_tokens or 0
        self.last_prompt_tokens = prompt_tokens(usage)

    def dollars(self):
        return sum(self.tokens[k] * PRICES[k] / 1_000_000 for k in PRICES)

    def summary(self):
        t = self.tokens
        prompt = t["input"] + t["cache_read"] + t["cache_write"]
        hit = t["cache_read"] / prompt if prompt else 0
        return f"{prompt + t['output']:,} tokens, {hit:.0%} from cache, ${self.dollars():.4f}"


# Compact when one request's prompt reaches this many tokens. The window
# is much larger; compacting early keeps every call fast and cheap.
COMPACT_AT_TOKENS = 150_000

SUMMARY_REQUEST = """Stop here and write a summary of this session so far, so that a fresh
session can continue the work without the full history. Include:
- the user's goal and every requirement or preference they stated
- what has been done: files changed and how
- what was checked (tests run, results) and what failed
- open problems and the next steps
Be specific: file paths, function names, commands, error messages."""


def prompt_tokens(usage):
    return usage.input_tokens + (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0)


def compact(client, messages, system, costs):
    """Summarize the conversation and return a fresh one that starts with
    the summary."""
    request = messages + [{"role": "user", "content": SUMMARY_REQUEST}]
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=system,
        tools=TOOLS,  # same tools as before, so the cached prefix still matches
        messages=request,
        cache_control={"type": "ephemeral"},
        **REQUEST_EXTRAS,
    )
    costs.add(response.usage)
    summary = "".join(b.text for b in response.content if b.type == "text")
    return [
        {
            "role": "user",
            "content": f"This session continues earlier work. Summary of what happened so far:\n\n{summary}",
        },
        {"role": "assistant", "content": "Understood. I have the context and will continue from here."},
    ]


MEMORY_FILES = ("AGENTS.md", "CLAUDE.md")
MAX_MEMORY_CHARS = 20_000

SYSTEM_PROMPT = """You are tinycoder, a coding agent working in the user's repository.

Working directory: {cwd}
Operating system: {os}

How to work:
- Look before you change: list and read the relevant files first.
- Prefer small, precise edits with edit_file over rewriting whole files.
- You can only change files inside the working directory; the shell cannot write elsewhere.
- To answer a question that needs reading many files, use delegate.
- For tasks with several steps, write a plan with update_todos and keep it current.
- After changing code, run the tests or the program to check your work.
- If a command fails, read the error and fix the cause; do not retry blindly.
- When you are done, say briefly what you changed and how you checked it."""


def load_project_memory(directory="."):
    """Return the first memory file found in directory, or ''."""
    for name in MEMORY_FILES:
        path = Path(directory) / name
        if path.is_file():
            text = path.read_text()[:MAX_MEMORY_CHARS]
            return f"Project notes from {name}:\n\n{text}"
    return ""


def build_system_prompt(directory="."):
    prompt = SYSTEM_PROMPT.format(cwd=os.path.abspath(directory), os=platform.system())
    memory = load_project_memory(directory)
    return f"{prompt}\n\n{memory}" if memory else prompt


TODO_MARKS = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}


class TodoList:
    def __init__(self, show=print):
        self.items = []
        self.show = show

    def update(self, items):
        """Replace the whole list. Sending the full list every time is simpler
        for the model than editing single items."""
        for item in items:
            if item.get("status") not in TODO_MARKS:
                raise ValueError(f"status must be one of {sorted(TODO_MARKS)}")
        self.items = items
        rendered = self.render()
        self.show(rendered)
        return rendered

    def render(self):
        if not self.items:
            return "(todo list is empty)"
        return "\n".join(f"{TODO_MARKS[i['status']]} {i['text']}" for i in self.items)


TODOS = TodoList()

BASH_TIMEOUT = 120  # seconds
MAX_OUTPUT = 20_000  # characters; long outputs flood the context window


def bash(command):
    proc = subprocess.run(
        sandboxed(command), cwd=WORKSPACE, env=clean_env(), capture_output=True, text=True, timeout=BASH_TIMEOUT
    )
    output = proc.stdout + proc.stderr
    if len(output) > MAX_OUTPUT:
        output = output[:MAX_OUTPUT] + f"\n... truncated ({len(output)} characters total)"
    return f"exit code {proc.returncode}\n{output}"


def edit_file(path, old_text, new_text):
    """Replace old_text with new_text. old_text must appear exactly once,
    so the model cannot accidentally change the wrong place."""
    p = safe_path(path)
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
        "name": "update_todos",
        "description": "Write or update your plan as a todo list. Use it for any task with 3 or more steps: "
        "write the plan first, mark one item in_progress while you work on it, mark it done when it is "
        "finished and checked. Always send the complete list.",
        "input_schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "done"]},
                        },
                        "required": ["text", "status"],
                    },
                }
            },
            "required": ["items"],
        },
    },
    {
        "name": "delegate",
        "description": "Hand a read-only research task to a sub-agent with a fresh context, and get back a "
        "short report. Use it for questions that need reading many files, so they do not fill your own "
        "context. Write the task so it stands alone: the sub-agent sees nothing of this conversation.",
        "input_schema": {
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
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
    "update_todos": lambda args: TODOS.update(args["items"]),
}

# Sub-agents only read, so they never need approval and cannot break anything.
SUBAGENT_TOOL_NAMES = {"read_file", "list_files"}
SUBAGENT_MAX_STEPS = 30

SUBAGENT_SYSTEM = """You are a research sub-agent inside a coding agent. You get one task.
Investigate with your read-only tools, then answer with a short, specific
report: file paths, function names, line-level facts. No preamble.
Working directory: {cwd}"""


def run_subagent(client, task, costs):
    """Run a fresh, read-only agent loop on one task and return its report."""
    tools = [t for t in TOOLS if t["name"] in SUBAGENT_TOOL_NAMES]
    system = SUBAGENT_SYSTEM.format(cwd=os.getcwd())
    messages = [{"role": "user", "content": task}]
    for _ in range(SUBAGENT_MAX_STEPS):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=system,
            tools=tools,
            messages=messages,
            cache_control={"type": "ephemeral"},
            **REQUEST_EXTRAS,
        )
        costs.add(response.usage)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text") or "(no report)"
        results = []
        for block in response.content:
            if block.type == "tool_use":
                output, is_error = run_tool(block.name, block.input)
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": is_error}
                )
        messages.append({"role": "user", "content": results})
    return f"(sub-agent stopped after {SUBAGENT_MAX_STEPS} steps without a final report)"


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


def run_turn(client, messages, approver, system, costs, on_tool=print, on_text=print_live):
    """Let the model work until it stops calling tools. Text is streamed
    through on_text as it arrives; the final text is also returned."""
    while True:
        # Streaming also lets us raise max_tokens: a long non-streaming
        # request can hit an HTTP timeout, a stream cannot.
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=64000,
            system=system,
            tools=TOOLS,
            messages=messages,
            # Cache everything up to the end of the conversation. The next
            # call starts with the same bytes and reads them from cache.
            cache_control={"type": "ephemeral"},
            **REQUEST_EXTRAS,
        ) as stream:
            for chunk in stream.text_stream:
                on_text(chunk)
            response = stream.get_final_message()
        on_text("\n")
        costs.add(response.usage)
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
            elif block.name == "delegate":
                # Needs the client, so it is handled here, not in HANDLERS.
                output, is_error = run_subagent(client, block.input["task"], costs), False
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
    system = build_system_prompt()  # built once: it stays the same all session
    costs = CostTracker()
    print("tinycoder step 11. Ctrl-D to quit.")
    while True:
        try:
            user_input = input("\nyou> ")
        except EOFError:
            return
        if not user_input.strip():
            continue
        # Compact between turns, never inside one: mid-turn the model is in
        # the middle of a tool loop and a summary would lose its place.
        if costs.last_prompt_tokens >= COMPACT_AT_TOKENS:
            print(f"  [compacting: last request was {costs.last_prompt_tokens:,} tokens]")
            messages = compact(client, messages, system, costs)
        messages.append({"role": "user", "content": user_input})
        print("\nagent> ", end="")
        run_turn(client, messages, approver, system, costs)
        print(f"  [{costs.summary()}]")


if __name__ == "__main__":
    main()
