"""Step 12: evals.

You changed the system prompt. Is the agent better now, or worse? Trying
it by hand on one example tells you almost nothing. An eval runs the
agent on a fixed set of tasks, checks each result with a script, and
reports a pass rate, the cost and the time. Run it before and after a
change and compare the numbers.

Each task lives in tasks/<name>/:
  repo/      the starting files, copied to a fresh temp directory per run
  task.md    the prompt given to the agent
  check.sh   exits 0 if the task was solved

Usage:
  python steps/12_evals/evals.py                 # all tasks, once
  python steps/12_evals/evals.py --runs 3        # repeat: agents are not deterministic
  python steps/12_evals/evals.py fix_off_by_one  # one task
"""

import argparse
import importlib.util
import shutil
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"
AGENT_FILE = HERE.parent / "11_sandbox" / "agent.py"
CHECK_TIMEOUT = 120


def load_agent():
    spec = importlib.util.spec_from_file_location("tinycoder_agent", AGENT_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_workspace(task_dir):
    """Copy the task's repo into a temp dir and commit it, so checks can diff."""
    workspace = Path(tempfile.mkdtemp(prefix=f"tinycoder-{task_dir.name}-")).resolve()
    shutil.copytree(task_dir / "repo", workspace, dirs_exist_ok=True)
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                ["git", "-c", "user.name=eval", "-c", "user.email=eval@localhost", "commit", "-qm", "start"]):
        subprocess.run(cmd, cwd=workspace, check=True)
    return workspace


def run_check(task_dir, workspace):
    env = {**os.environ, "PYTHON": sys.executable}  # check scripts call "$PYTHON"
    proc = subprocess.run(
        ["/bin/sh", str(task_dir / "check.sh")],
        cwd=workspace, env=env, capture_output=True, text=True, timeout=CHECK_TIMEOUT,
    )
    return proc.returncode == 0


def run_task(agent, client, task_dir):
    """Run the agent on one task without a human: every tool call is approved,
    and the sandbox from step 11 is what keeps it inside the workspace."""
    workspace = prepare_workspace(task_dir)
    agent.WORKSPACE = workspace  # the sandbox and file tools follow this
    costs = agent.CostTracker()
    messages = [{"role": "user", "content": (task_dir / "task.md").read_text()}]
    started = time.monotonic()
    error = None
    try:
        agent.run_turn(
            client,
            messages,
            agent.Approver(ask=lambda _: "always"),
            agent.build_system_prompt(str(workspace)),
            costs,
            on_tool=lambda _: None,
            on_text=lambda _: None,
        )
    except Exception as exc:  # a crash is a failed run, not a crashed eval
        error = f"{type(exc).__name__}: {exc}"
    passed = error is None and run_check(task_dir, workspace)
    return {
        "task": task_dir.name,
        "passed": passed,
        "seconds": time.monotonic() - started,
        "dollars": costs.dollars(),
        "error": error,
        "workspace": workspace,
    }


def main():
    parser = argparse.ArgumentParser(description="Run tinycoder on the eval tasks.")
    parser.add_argument("tasks", nargs="*", help="task names (default: all)")
    parser.add_argument("--runs", type=int, default=1, help="runs per task")
    args = parser.parse_args()

    import anthropic  # imported here so the tests can run this file without it

    agent = load_agent()
    client = anthropic.Anthropic()
    names = args.tasks or sorted(p.name for p in TASKS.iterdir() if p.is_dir())

    results = []
    for name in names:
        for run in range(args.runs):
            r = run_task(agent, client, TASKS / name)
            results.append(r)
            status = "PASS" if r["passed"] else "FAIL"
            print(f"{status}  {name:<20} run {run + 1}  {r['seconds']:6.1f}s  ${r['dollars']:.4f}  {r['workspace']}")
            if r["error"]:
                print(f"      {r['error']}")

    passed = sum(r["passed"] for r in results)
    total_cost = sum(r["dollars"] for r in results)
    print(f"\n{passed}/{len(results)} passed, ${total_cost:.4f} total")


if __name__ == "__main__":
    main()
