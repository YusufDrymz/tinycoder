"""Step 01: a chat loop.

No tools yet. We keep the whole conversation in a list and send it on
every turn, because the API is stateless: the model only knows what is
in `messages`.
"""

import anthropic

MODEL = "claude-opus-5-5"

# If the model declines a request, the API retries it on a fallback model
# inside the same call. "default" lets the API pick the fallback.
REQUEST_EXTRAS = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


def ask(client, messages):
    """Send the conversation, append the reply to it and return its text."""
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        messages=messages,
        **REQUEST_EXTRAS,
    )
    # Keep the full content (not just the text): later steps need every block.
    messages.append({"role": "assistant", "content": response.content})
    if response.stop_reason == "refusal":
        return "[the model declined this request]"
    return "".join(block.text for block in response.content if block.type == "text")


def main():
    client = anthropic.Anthropic()
    messages = []
    print("tinycoder step 01. Ctrl-D to quit.")
    while True:
        try:
            user_input = input("\nyou> ")
        except EOFError:
            return
        if not user_input.strip():
            continue
        messages.append({"role": "user", "content": user_input})
        print("\nagent>", ask(client, messages))


if __name__ == "__main__":
    main()
