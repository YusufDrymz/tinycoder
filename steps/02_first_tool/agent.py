"""Step 02: the agent loop and a first tool.

An agent is a chat loop with one extra rule: when the model asks to use
a tool, we run the tool, send the result back and let the model continue.
We repeat until the model answers without asking for a tool.
"""

from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"
REQUEST_EXTRAS = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


def read_file(path):
    return Path(path).read_text()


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
]

# What we run: the Python function behind each tool name.
HANDLERS = {"read_file": lambda args: read_file(args["path"])}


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
    print("tinycoder step 02. Ctrl-D to quit.")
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
