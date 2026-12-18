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
        self.beta = NS(messages=NS(create=self.create, stream=self.stream))

    def create(self, **kwargs):
        # Copy the list: the agent keeps appending to it after this call.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)

    def stream(self, **kwargs):
        return FakeStream(self.create(**kwargs))


class FakeStream:
    def __init__(self, response):
        self.response = response
        self.text_stream = [b.text for b in response.content if b.type == "text"]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.response


def usage(input=0, output=0, read=0, write=0):
    return NS(input_tokens=input, output_tokens=output, cache_read_input_tokens=read, cache_creation_input_tokens=write)


def reply(*blocks, stop="end_turn", use=None):
    return NS(content=list(blocks), stop_reason=stop, usage=use or usage(10, 5))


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


def test_05_streams_text_live():
    agent = load("05_streaming")
    client = FakeClient(reply(text("Hello "), text("world")))
    chunks = []
    out = agent.run_turn(
        client, [{"role": "user", "content": "x"}], agent.Approver(), on_tool=lambda _: None, on_text=chunks.append
    )
    assert out == "Hello world"
    assert chunks[:2] == ["Hello ", "world"]


def test_06_loads_project_memory(tmp_path):
    agent = load("06_project_memory")
    assert "Project notes" not in agent.build_system_prompt(str(tmp_path))
    (tmp_path / "AGENTS.md").write_text("Run tests with make test.")
    prompt = agent.build_system_prompt(str(tmp_path))
    assert "Run tests with make test." in prompt and str(tmp_path) in prompt


def test_06_sends_system_prompt():
    agent = load("06_project_memory")
    client = FakeClient(reply(text("ok")))
    agent.run_turn(
        client, [{"role": "user", "content": "x"}], agent.Approver(), "SYS",
        on_tool=lambda _: None, on_text=lambda _: None,
    )
    assert client.requests[0]["system"] == "SYS"


def test_07_tracks_cost_and_enables_cache():
    agent = load("07_caching_and_cost")
    client = FakeClient(
        reply(tool_use("t1", "list_files", {"path": "."}), stop="tool_use", use=usage(1000, 100, 0, 9000)),
        reply(text("done"), use=usage(200, 50, 10000, 0)),
    )
    costs = agent.CostTracker()
    agent.run_turn(
        client, [{"role": "user", "content": "x"}], agent.Approver(), "SYS", costs,
        on_tool=lambda _: None, on_text=lambda _: None,
    )
    assert client.requests[0]["cache_control"] == {"type": "ephemeral"}
    assert costs.tokens == {"input": 1200, "output": 150, "cache_read": 10000, "cache_write": 9000}
    # 1200*4 + 150*20 + 10000*0.2 + 9000*5 = 54800 per million
    assert abs(costs.dollars() - 0.0548) < 1e-9
    assert "from cache" in costs.summary()


def quiet_turn(agent, client, messages, costs, **kw):
    return agent.run_turn(
        client, messages, agent.Approver(ask=lambda _: "a"), "SYS", costs,
        on_tool=lambda _: None, on_text=lambda _: None, **kw,
    )


def test_08_compact_starts_fresh_conversation():
    agent = load("08_compaction")
    client = FakeClient(reply(text("Goal: fix parser. Done: edited parse.py.")))
    costs = agent.CostTracker()
    old = [{"role": "user", "content": "fix the parser"}, {"role": "assistant", "content": [text("done")]}]
    fresh = agent.compact(client, old, "SYS", costs)
    assert client.requests[0]["messages"][-1]["content"] == agent.SUMMARY_REQUEST
    assert "Goal: fix parser" in fresh[0]["content"] and fresh[1]["role"] == "assistant"
    assert len(old) == 2  # the old conversation is not edited in place


def test_08_tracks_last_prompt_size():
    agent = load("08_compaction")
    costs = agent.CostTracker()
    costs.add(usage(input=100, read=150_000, write=50))
    assert costs.last_prompt_tokens == 150_150 >= agent.COMPACT_AT_TOKENS


def test_09_todo_list():
    agent = load("09_planning")
    todos = agent.TodoList(show=lambda _: None)
    out = todos.update([{"text": "read code", "status": "done"}, {"text": "fix bug", "status": "in_progress"}])
    assert out == "[x] read code\n[~] fix bug"
    with pytest.raises(ValueError):
        todos.update([{"text": "x", "status": "maybe"}])


def test_10_delegate_runs_readonly_subagent(tmp_path, monkeypatch):
    agent = load("10_subagents")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "retry.py").write_text("def retry(): pass")
    client = FakeClient(
        reply(tool_use("t1", "delegate", {"task": "find the retry logic"}), stop="tool_use"),  # main agent
        reply(tool_use("s1", "read_file", {"path": "retry.py"}), stop="tool_use"),  # sub-agent
        reply(text("retry() is in retry.py")),  # sub-agent report
        reply(text("It is in retry.py")),  # main agent answer
    )
    out = quiet_turn(agent, client, [{"role": "user", "content": "where is retry?"}], agent.CostTracker())
    assert out == "It is in retry.py"
    sub_tools = {t["name"] for t in client.requests[1]["tools"]}
    assert sub_tools == {"read_file", "list_files"}
    assert client.requests[1]["messages"] == [{"role": "user", "content": "find the retry logic"}]
    report = tool_results(client.requests[3]["messages"][-1])["t1"]
    assert report["content"] == "retry() is in retry.py"


def test_11_file_tools_stay_in_workspace(tmp_path):
    agent = load("11_sandbox")
    agent.WORKSPACE = tmp_path.resolve()
    (tmp_path / "a.txt").write_text("ok")
    assert agent.read_file("a.txt") == "ok"
    with pytest.raises(PermissionError):
        agent.read_file("../outside.txt")
    (tmp_path / "link").symlink_to("/etc")
    with pytest.raises(PermissionError):
        agent.list_files("link")


def test_11_shell_has_no_secrets(tmp_path, monkeypatch):
    agent = load("11_sandbox")
    agent.WORKSPACE = tmp_path.resolve()
    monkeypatch.setenv("MY_API_KEY", "hunter2")
    assert "hunter2" not in agent.bash("env")


EVALS = STEPS / "12_evals"


def load_evals():
    spec = importlib.util.spec_from_file_location("evals", EVALS / "evals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("task", sorted(p.name for p in (EVALS / "tasks").iterdir()))
def test_12_checks_fail_before_the_fix(task):
    evals = load_evals()
    workspace = evals.prepare_workspace(EVALS / "tasks" / task)
    assert evals.run_check(EVALS / "tasks" / task, workspace) is False


def test_12_eval_passes_when_agent_fixes_task():
    evals = load_evals()
    agent = evals.load_agent()
    fix = {"path": "pages.py", "old_text": "return items // per_page", "new_text": "return -(-items // per_page)"}
    client = FakeClient(
        reply(tool_use("t1", "edit_file", fix), stop="tool_use"),
        reply(text("Fixed the rounding.")),
    )
    result = evals.run_task(agent, client, EVALS / "tasks" / "fix_off_by_one")
    assert result["passed"] is True, result
    assert result["dollars"] > 0
