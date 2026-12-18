# Self-Healing Code Generator

A local, zero-cost, test-driven coding agent built with **LangGraph**. It takes a
small coding task plus a `pytest` file, asks an LLM to write the solution, runs
the tests in a sandbox, and **automatically fixes the code when the tests fail**.
If it still cannot pass after the retry cap, it **pauses and asks a human** what
to do.

> v1 is a learning and portfolio project: a command-line tool that runs locally
> and costs nothing to run. Scope: **4-node LangGraph loop, local run, free tier.**

---

## Table of contents

- [Why this exists](#why-this-exists)
- [How it works (flow)](#how-it-works-flow)
- [Architecture](#architecture)
- [Graph, state and routing](#graph-state-and-routing)
- [Human-in-the-loop design](#human-in-the-loop-design)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [The 5 benchmark tasks](#the-5-benchmark-tasks)
- [Task format](#task-format)
- [Configuration](#configuration)
- [Setup](#setup)
- [Usage](#usage)
- [Error handling](#error-handling)
- [Testing](#testing)
- [Design decisions](#design-decisions)
- [Goals, non-goals and success criteria](#goals-non-goals-and-success-criteria)
- [Limitations](#limitations)

---

## Why this exists

- LLM-written code often fails on the first try, and fixing it by hand is slow.
- A test-driven loop — **write → test → read error → fix** — removes most of that
  manual work.
- It is deliberate hands-on practice with four LangGraph ideas: **error loops**,
  a **sandbox node**, a **retry cap**, and **`interrupt()`**.

---

## How it works (flow)

One run, from start to finish:

1. `main.py` reads `task.md` and `test_solution.py` into the starting state.
2. **coder** builds a prompt from the state, calls the LLM, extracts the code,
   and sets `attempt` to 1.
3. **sandbox** writes the code and tests into a temp folder, runs `pytest`, and
   stores `tests_passed` and `test_output`.
4. **after_sandbox** decides: pass → end; fail with retries left → analyzer;
   fail with none left → human_review.
5. **analyzer** stores a short diagnosis; **coder** runs again with the code, the
   diagnosis, and the tests.
6. Steps 3–5 repeat until the tests pass or the retries are used up.
7. **human_review** pauses via `interrupt()`. The developer approves, edits, or
   rejects with feedback, and the graph continues.
8. `main.py` saves the final code, status, attempts and time.

```
START
  │
  ▼
coder ──────► sandbox ──(pass)──────────────────────────► END   [status: passed]
  ▲              │
  │              ├─(fail, retries left)──► analyzer ─┐
  │              │                                   │
  │              └─(retries used up)────► human_review
  │                                        │   │   │
  └────────────────────────────────(reject)┘   │   └─(approve)─► END [approved]
                                               └─(edit)─► sandbox  (re-test)
```

Purple nodes call the LLM (**coder**, **analyzer**). The green node runs code
(**sandbox**). Grey nodes are control points (**START / END / human_review**).
Conditional routing happens **after sandbox** and **after human_review**.

---

## Architecture

v1 is a single LangGraph `StateGraph` with **four nodes that share one state
object**.

| Component | Type | Responsibility |
|---|---|---|
| `coder` | LLM node | Writes the first draft and every fix; increments `attempt`. |
| `sandbox` | Code node | Runs `pytest` on the current code in a subprocess; returns pass/fail and the output. |
| `analyzer` | LLM node | Reads the failure output and writes a short diagnosis. |
| `human_review` | Human node | Pauses with `interrupt()`; applies the approve / edit / reject decision. |
| `routing` | Plain functions | `after_sandbox` and `after_human` choose the next node. Holds the retry cap. |
| `llm client + prompts` | Support | One place for the model setup and prompt text. |
| `utils` | Support | Temp-file handling and parsing of LLM replies and pytest output. |
| `checkpointer` | Support | `MemorySaver`; stores state so a paused run can resume. |

### System context

| Element | Role |
|---|---|
| Developer | Starts runs from the CLI; answers the `interrupt()` prompt when asked. |
| CLI (`main.py`) | Loads tasks, starts one graph run per task, saves results. |
| LangGraph app | The graph, state and checkpointer — the core of v1. |
| Groq API | External LLM used by the coder and analyzer nodes. |
| Local filesystem | Task folders (input), temp folders (sandbox), `runs/` folder (results). |

---

## Graph, state and routing

### Graph wiring

| From | To | Type |
|---|---|---|
| `START` | `coder` | Fixed |
| `coder` | `sandbox` | Fixed |
| `sandbox` | `END` / `analyzer` / `human_review` | Conditional (`after_sandbox`) |
| `analyzer` | `coder` | Fixed |
| `human_review` | `END` / `sandbox` / `coder` | Conditional (`after_human`) |

The graph is compiled with a `MemorySaver` checkpointer. Each run uses a
`thread_id` so a paused run can be resumed with `Command(resume=...)`.

### State

A single `TypedDict` is shared by all nodes. Nodes read from it and return
**only the fields they change**; nodes never call each other — only the graph
decides the order.

| Field | Type | Set by | Purpose |
|---|---|---|---|
| `task` | `str` | main | Task description from `task.md`. |
| `tests` | `str` | main | Contents of `test_solution.py`. |
| `code` | `str` | coder, human_review | Current solution source code. |
| `test_output` | `str` | sandbox | Captured pytest output (capped). |
| `tests_passed` | `bool` | sandbox | `True` when pytest exit code is 0. |
| `diagnosis` | `str` | analyzer | Short explanation of what failed and why. |
| `attempt` | `int` | coder, human_review | Number of coder runs. Starts at 0. |
| `human_decision` | `str \| None` | human_review | `approve`, `edit`, or `reject`. |
| `human_feedback` | `str \| None` | human_review, coder | Feedback from a reject; cleared after the coder uses it. |
| `status` | `str` | routing, human_review | `passed`, `approved`, or `running`. |

### Routing rules (plain functions, unit-testable)

**After sandbox**

| Condition | Next | Status |
|---|---|---|
| `tests_passed` is `True` | `END` | `passed` |
| `tests_passed` is `False` and `attempt <= MAX_RETRIES` | `analyzer` | `running` |
| `tests_passed` is `False` and `attempt > MAX_RETRIES` | `human_review` | `running` |

`attempt` counts coder runs. With `MAX_RETRIES = 3` the coder can run up to
**4 times: one first draft plus 3 retries.**

**After human_review**

| Decision | State changes | Next |
|---|---|---|
| `approve` | `status = approved` | `END` |
| `edit` | `code = human code` | `sandbox` (re-test) |
| `reject` | `human_feedback = feedback`, `attempt = 0` | `coder` |

If an edited solution still fails, sandbox routing sends it back to
`human_review` because the attempt count is above the cap.

---

## Human-in-the-loop design

- `human_review` calls `interrupt()` with the **code, test output, and attempt
  count**.
- The checkpointer saves the state at that point. The run is identified by a
  `thread_id`.
- The developer resumes the run with a decision value using
  `Command(resume=...)`, shaped like `{decision, code?, feedback?}`.
- On resume the node restarts from the top, so it has **no side effects before
  `interrupt()`**.
- An `edit` goes back through the **sandbox**, so human-written code is tested
  like any other code.

---

## Tech stack

| Part | Choice | Notes |
|---|---|---|
| Language | Python 3.11+ | |
| Orchestration | LangGraph | `StateGraph` with conditional edges and `interrupt()`. |
| LLM provider | Groq (free tier) | Model name set in config; pick a current model from Groq's list. |
| LLM client | `langchain-groq` | Wrapped in one client module so the model is easy to swap. |
| Test runner | `pytest` | Run in a subprocess. |
| Checkpointer | `MemorySaver` (in-memory) | Required for `interrupt()`; data is lost when the process ends. |
| Config | `python-dotenv` + `config.py` | API key in `.env`, **never committed**. |

---

### Dependency rules

- `graph.py` is the **only** file that knows the full flow.
- `sandbox.py` **never** imports anything from the `llm` package.
- Prompts live **only** in `prompts.py`; routing logic lives **only** in
  `routing.py`.

---

## The 5 benchmark tasks

| # | Task |
|---|---|
| 1 | FizzBuzz |
| 2 | Palindrome |
| 3 | CSV parser |
| 4 | Merge intervals |
| 5 | LRU cache |

Each task has **4–6 tests**, including at least one tricky edge case.

---

## Task format

Each benchmark task is a folder under `tasks/`:

```
tasks/02_palindrome/
  task.md            # description, exact function name and signature
  test_solution.py   # pytest file, imports from solution
```

Task descriptions state the **exact function or class name and signature**, and
the tests import from `solution`.

---

## Configuration

Settings live in one config file (`src/config.py`), with the API key in `.env`.

| Setting | Default | Meaning |
|---|---|---|
| `MAX_RETRIES` | `3` | Fix retries after the first draft. |
| `SANDBOX_TIMEOUT` | `10` (seconds) | Time limit for one pytest run. |
| `OUTPUT_CAP` | `3000` (characters) | Max test output kept in state. |
| `MODEL_NAME` | set in config | Groq model used by coder and analyzer. |
| `TEMPERATURE` | `0` | LLM randomness (repeatable output). |
| `GROQ_API_KEY` | from `.env` | **Never committed to git.** |

---

## Setup

```bash
# 1. Create and activate a virtual environment (Python 3.11+)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Groq API key
#    Copy .env.example to .env and set GROQ_API_KEY
```

Get a free API key from Groq and put it in `.env` as `GROQ_API_KEY=...`. The
`.env` file is gitignored and should never be committed.

---

## Usage

Run the CLI from the `server/` folder:

```bash
# Run all 5 benchmark tasks and save per-task results + a summary
python main.py

# Run a single task (example)
python main.py tasks/02_palindrome
```

A CLI command runs all 5 tasks and saves **per-task results** and a **summary**.

### Output

For every task, the run saves the final `solution.py` and a log with **status,
attempts used, and time taken**. A summary file for the whole run is written with
**one row per task**. Results go to the `runs/` folder, which is gitignored.

---

## Error handling

| Situation | Handling |
|---|---|
| LLM call fails or is rate-limited | Short wait and retry up to 2 times, then mark the task as errored. |
| No code block in LLM reply | Retry the call once; if still missing, count as a failed attempt. |
| pytest cannot import the solution | Treated as a test failure; the error goes to the analyzer. |
| Sandbox timeout | Failure with a `"timed out"` message; goes through normal routing. |
| Resume value is invalid | Ask again; do not change state. |

---

## Testing

- **Unit tests**: the routing functions (`test_routing.py`) and the
  code-extraction parser (`test_parsing.py`).
- **Sandbox test**: with a known good and a known bad solution (no LLM needed).
- **Graph test**: with a fake LLM that returns scripted replies, to check the
  loop, the cap, and each human decision.
- **End-to-end**: run the 5 benchmark tasks against the real LLM.
- **Force the human path** by lowering `MAX_RETRIES` or using a task that cannot
  pass.

```bash
pytest
```

---

## Design decisions

| Decision | Reason |
|---|---|
| One coder node for first draft and fixes | Less code and less state than separate generate/fix nodes. |
| Retry cap in plain code | Predictable, testable, and cannot be "talked out of" by the LLM. |
| Interrupt only after retries are used up | Benchmark runs stay automatic; the human is asked only when needed. |
| Subprocess sandbox with timeout | Simple and free; enough for the author's own tasks in v1. |
| `MemorySaver` checkpointer | No database needed; enough to learn `interrupt()` and resume. |
| Analyzer returns text, not code | Keeps **one** node responsible for writing code. |

---

## Goals, non-goals and success criteria

### Goals (v1)

- Generate a solution that passes a given pytest file.
- Automatically retry with error feedback, up to **3 retries**.
- Pause for human input when retries are used up.
- Run **5 small benchmark tasks** and record the results.
- Build and run everything on **free tools**.

### Non-goals (not in v1)

- Planner node, multi-file projects, or large codebases.
- Docker/hardened sandboxing, parallel runs, web API, or UI.
- Persistent database storage or running other people's code.

### Success criteria

| Metric | Target |
|---|---|
| Benchmark pass rate | All 5 tasks reach green tests within 3 retries. |
| Loop is exercised | At least one task needs a retry, so the error loop is proven. |
| Human path works | `interrupt()` pause and resume demonstrated at least once. |
| Retry cap works | A run that cannot pass stops at the cap and pauses; it never loops forever. |
| Cost | **$0 spent.** |

---

## Limitations

- The sandbox is **not a security boundary**. v1 only runs the author's own
  benchmark tasks on a local machine.
- `MemorySaver` is in-memory, so a paused run is lost when the process ends.
- One external dependency: the **Groq API** (free tier) over the internet.
- No servers, containers, or databases.

---

*Version v1 (1.0) — Author: Saad — Status: Draft for build.*
