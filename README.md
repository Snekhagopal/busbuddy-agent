# BusBuddy: a bus-booking AI agent

![tests](https://github.com/Snekhagopal/busbuddy-agent/actions/workflows/tests.yml/badge.svg)

One message in, one bus seat held out: BusBuddy searches buses, reads the reviews, picks a seat, asks you before it holds anything, then sends the ticket to your WhatsApp. It runs **free on an 8 GB laptop** with a local open model (Qwen 2.5 7B through Ollama).

```text
You:  Book me a bus from Chennai to Bangalore this Friday night. AC sleeper, under 1200 rupees, window seat.
      ... Hold B101 seat 12U and create a payment link? [y/n] y
Bot:  Held seat 12U on Kaveri Travels B101, 2026-12-11 at 21:30, 1150 rupees.
      Hold H-7781 (15 minutes). Pay here: https://pay.busbuddy.example/H-7781
```

The cheapest bus (B102, 980 rupees) is a trap: its reviews say the AC does not work. The agent reads the reviews and skips it.

## How it works (Build 4)

```mermaid
flowchart TD
    U([user message]) --> R[router: one small model call]
    R -->|cancel, refund, off-topic, attack| F([fixed reply, no tools])
    R -->|new booking| N[check_named: code]
    N -->|the bus you named does not fit| E([explain, book nothing])
    N --> P[planner]
    P --> L[lookup: search, reviews and seats in parallel]
    L --> A[agent]
    A <-->|read tools| T[(MCP servers: bus, payment, WhatsApp)]
    A --> C{critic: code checks, then the model}
    C -->|REVISE| A
    C -->|too many tries| G([give up and say why])
    C -->|ACCEPT| H{approve: you say y or n}
    H -->|no| D([nothing booked])
    H -->|yes| B[book: hold the seat, payment link]
    B -->|seat was just taken| A
    B --> W[notify: WhatsApp to your own phone]
```

## Live buses from the web (Build 6)

```bash
python -m build6_web.run "Chennai to Madurai tomorrow night, AC sleeper under 1000"
python -m ui.app          # choose "Live web"
```

Builds 1 to 5 use 5 sample buses in `data/seed.json`, so tests and evals always see the same data.
Build 6 works for any route: `router -> web_search -> choose -> answer`. It searches the web (no API key),
reads the route pages of known bus sites, and gives you the best match with a link.

What it can not do: hold a seat, take payment, show free seat numbers, or promise the fare for your
day. Bus sites list fares for a day they pick, so check your date on the site. Free search engines limit
how often you ask, and some sites refuse automated reads, so the number of buses changes between runs.
Only your cities and bus type go to the search engine.

## The same agent, 4 ways

| Build | What it adds | LLM calls | Tokens | Seconds |
|---|---|---|---|---|
| 1. Plain loop (`build1_plain`) | A hand-written tool loop, guards in code | 9 | 12,783 | 320 |
| 2. + MCP (`build2_mcp`) | Tools move into 3 MCP servers | 10 | 16,354 | 475 |
| 3. LangGraph (`build3_graph`) | A graph: planner, parallel lookup, critic, human approval | 4 | 2,265 | 146 |
| 4. LangGraph + MCP (`build4_graph_mcp`) | The graph, with the MCP tools | 4 | 2,318 | 117 |

One main booking per build on an M1 MacBook Air with 8 GB, from `python -m busbuddy.report --all`.
The loops (1, 2) let the model ask for every tool one by one, and send the whole growing conversation back each time. The graphs (3, 4) do the reads in code, in parallel, and call the model only to decide: about **5 times fewer tokens and 3 times faster**.

`build5_team` is a stretch version: a manager agent with three specialist agents. It made about 3 times more model calls for the same answer, so the single agent stays the main build.

## Proof

- **120 tests**, no model needed. GitHub Actions runs them on every push. `pytest -m llm` runs 10 more against the real model.
- **A 12-case eval** (`evals/`): code checks for the result and for the steps the agent took, plus an LLM judge that is shown but not scored. The first run scored **8/12**. The eval found 4 real bugs: it booked a past date, it could not explain a named bus over budget, it gave a vague give-up message, and one answer ran away after a seat was taken. After fixes in code: **12/12**.
- **Tracing** (`busbuddy/trace.py`): every run writes each node, model call (tokens in and out, tokens per second), tool call and guard block to `traces/`. A token budget stops a run that goes over 60,000 tokens.

```text
$ python -m busbuddy.report --last
   79.2s node  lookup            0.4s
   79.2s     tool  search_buses      0.3s  {"from_city": "Chennai", "to_city": "Bangalore", ...} ok
   79.5s     tool  get_reviews       0.0s  {"bus_id": "B101"} ok
   ...
  166.7s     tool  hold_seat         0.0s  {"bus_id": "B101", "seat": "12U"} ok
  166.8s     guard book              0.0s  Seat 12U on B101 was just taken. Free seats on B101 now: 8U, 12L ...
  166.8s node  agent            26.5s
  ...
6 LLM calls, 10 tool calls (0 errors), 1 guard blocks, 4,162 tokens (3,819 in, 343 out), 222.0s, $0.0000
```

## Run it

You need Python 3.12 and [Ollama](https://ollama.com).

```bash
git clone https://github.com/Snekhagopal/busbuddy-agent.git && cd busbuddy-agent
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b
pytest
python -m build4_graph_mcp.run "Book me a bus from Chennai to Bangalore this Friday night. AC sleeper, under 1200 rupees, window seat."
python -m busbuddy.report --last
```

Add `--taken` to watch another customer take your seat while you decide, and the agent pick another one.
Run the eval with `caffeinate -i python -m evals.run_eval --k 1` (about 25 minutes on an 8 GB Mac).

### The web page

A Next.js page (`frontend/`) talks to the agent through a small FastAPI server (`api/server.py`). You also need Node.js.

```bash
# terminal 1, in the project folder (Ollama must be running)
source .venv/bin/activate && python -m api.server     # http://127.0.0.1:8000

# terminal 2
cd frontend && npm install && npm run dev             # http://localhost:3000
```

Choose "Find real buses" for live web search, or "Full booking demo" for the whole agent on the sample buses.
The model runs on your computer, so an answer can take a minute or two: press Stop, or ask again, to end it.

## What I learned from a small local model

- **Rules go in code, not in the prompt.** The 7B model skipped steps, invented hold ids and once booked a date that had passed. Guards, the critic's day and direction checks, and `check_named` are plain Python.
- **Measure before you trust.** The eval caught bugs that every manual demo missed, and the 7B judge was wrong on 4 of 9 replies, so the score comes from code checks.
- **A hang can be a runaway answer.** One run "hung" for 10 minutes. The Ollama log showed 5,600 tokens still being written. A `num_predict` cap fixed it.
- **The model name is in one place** (`busbuddy/config.py`). A bigger hosted model is a one-line change, and the eval would show whether it is worth the price.

## What I'd do next

Real bus and payment APIs (a payment provider in test mode), memory of the user's favourite seat, and pass^3 in CI on a bigger model.

## Layout

```text
busbuddy/          shared code: tools, guards, router, prompts, dates, trace, report
servers/           4 MCP servers: bus, payment, WhatsApp, web
build1_plain/      Build 1: plain tool loop
build2_mcp/        Build 2: the loop with MCP tools
build3_graph/      Build 3: LangGraph
build4_graph_mcp/  Build 4: LangGraph with MCP tools
build5_team/       stretch: manager and specialist agents
build6_web/        Build 6: live buses from the web
ui/                the Gradio chat page
api/               FastAPI bridge for the web page
frontend/          the Next.js web page
evals/             12 golden cases, graders, LLM judge, saved results
tests/             pytest
```