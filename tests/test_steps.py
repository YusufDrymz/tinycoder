"""Offline tests: a scripted fake client stands in for the API, so every
step can be checked without an API key."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

STEPS = Path(__file__).resolve().parent.parent / "steps"


def load(step):
    path = STEPS / step / "agent.py"
    spec = importlib.util.spec_from_file_location(f"agent_{step}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


class FakeClient:
    """Returns scripted responses in order and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kwargs):
        # Copy the list: the agent keeps appending to it after this call.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def reply(*blocks, stop="end_turn"):
    return NS(content=list(blocks), stop_reason=stop)


def tool_results(message):
    return {r["tool_use_id"]: r for r in message["content"]}


def test_01_keeps_history():
    agent = load("01_chat")
    client = FakeClient(reply(text("hi")), reply(text("again")))
    messages = [{"role": "user", "content": "hello"}]
    assert agent.ask(client, messages) == "hi"
    messages.append({"role": "user", "content": "more"})
    assert agent.ask(client, messages) == "again"
    assert len(client.requests[1]["messages"]) == 3  # the full history is resent


def test_01_refusal():
    agent = load("01_chat")
    client = FakeClient(reply(stop="refusal"))
    assert "declined" in agent.ask(client, [{"role": "user", "content": "x"}])


def test_02_runs_tool_and_continues(tmp_path):
    agent = load("02_first_tool")
    f = tmp_path / "notes.txt"
    f.write_text("secret plan")
    client = FakeClient(
        reply(tool_use("t1", "read_file", {"path": str(f)}), stop="tool_use"),
        reply(text("The file says: secret plan")),
    )
    messages = [{"role": "user", "content": "read it"}]
    out = agent.run_turn(client, messages, on_tool=lambda _: None)
    assert out == "The file says: secret plan"
    result = tool_results(client.requests[1]["messages"][-1])["t1"]
    assert result["content"] == "secret plan" and result["is_error"] is False


def test_02_tool_error_goes_back_to_model(tmp_path):
    agent = load("02_first_tool")
    client = FakeClient(
        reply(tool_use("t1", "read_file", {"path": str(tmp_path / "missing")}), stop="tool_use"),
        reply(text("not found")),
    )
    agent.run_turn(client, [{"role": "user", "content": "x"}], on_tool=lambda _: None)
    result = tool_results(client.requests[1]["messages"][-1])["t1"]
    assert result["is_error"] is True and result["content"].startswith("Error:")


def test_02_parallel_tools_in_one_message(tmp_path):
    agent = load("02_first_tool")
    (tmp_path / "a").write_text("A")
    (tmp_path / "b").write_text("B")
    client = FakeClient(
        reply(
            tool_use("t1", "read_file", {"path": str(tmp_path / "a")}),
            tool_use("t2", "read_file", {"path": str(tmp_path / "b")}),
            stop="tool_use",
        ),
        reply(text("done")),
    )
    agent.run_turn(client, [{"role": "user", "content": "x"}], on_tool=lambda _: None)
    results = tool_results(client.requests[1]["messages"][-1])
    assert results["t1"]["content"] == "A" and results["t2"]["content"] == "B"


def test_03_edit_requires_unique_match(tmp_path):
    agent = load("03_file_tools")
    f = tmp_path / "x.py"
    f.write_text("a = 1\na = 1\n")
    with pytest.raises(ValueError, match="2 times"):
        agent.edit_file(str(f), "a = 1", "a = 2")
    with pytest.raises(ValueError, match="not found"):
        agent.edit_file(str(f), "b = 1", "b = 2")
    f.write_text("a = 1\nb = 1\n")
    agent.edit_file(str(f), "b = 1", "b = 2")
    assert f.read_text() == "a = 1\nb = 2\n"


def test_03_list_files_skips_noise(tmp_path):
    agent = load("03_file_tools")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("")
    assert agent.list_files(str(tmp_path)) == "src/main.py"


def test_03_write_creates_dirs(tmp_path):
    agent = load("03_file_tools")
    agent.write_file(str(tmp_path / "new" / "f.txt"), "hey")
    assert (tmp_path / "new" / "f.txt").read_text() == "hey"


def test_04_bash_reports_exit_code():
    agent = load("04_bash_and_approval")
    assert agent.bash("echo hi; exit 3").startswith("exit code 3\nhi")


def test_04_declined_call_is_not_run(tmp_path):
    agent = load("04_bash_and_approval")
    marker = tmp_path / "ran"
    client = FakeClient(
        reply(tool_use("t1", "bash", {"command": f"touch {marker}"}), stop="tool_use"),
        reply(text("ok, I won't")),
    )
    approver = agent.Approver(ask=lambda _: "n")
    agent.run_turn(client, [{"role": "user", "content": "x"}], approver, on_tool=lambda _: None)
    assert not marker.exists()
    result = tool_results(client.requests[1]["messages"][-1])["t1"]
    assert result["is_error"] is True and "declined" in result["content"]


def test_04_always_and_free_reads():
    agent = load("04_bash_and_approval")
    asked = []
    approver = agent.Approver(ask=lambda q: asked.append(q) or "a")
    assert approver.check("bash", {"command": "ls"}) is None
    assert approver.check("bash", {"command": "pwd"}) is None
    assert approver.check("read_file", {"path": "x"}) is None
    assert len(asked) == 1  # asked once, then trusted; reads never ask
