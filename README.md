# Project Nexus

> ## ▶ [Watch the video presentation and demo](https://youtu.be/hzqQZNelCwE)
>
> A walkthrough of the problem, architecture, design decisions and results, followed by a live demo of the system: **https://youtu.be/hzqQZNelCwE**

Nexus is a human-in-the-loop, multi-agent system for researching stock trades. It screens the market for momentum and trend setups, checks their historical edge, sizes the risk, has three agents argue about the evidence, and sends a briefing to a person.

**The code decides every number, the LLM reads and challenges, and the human executes.** No component can place an order.

> Research and education only, not financial advice. All bundled data is synthetic: the companies, prices, news and filings are invented.

## Quick start

You need Python 3.11 or later (developed on 3.14). You don't need an API key, Docker or market data account.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

nexus ui                              # web interface at http://localhost:8800
nexus demo                            # full trading cycle on synthetic data, about 30 seconds
nexus evaluate                        # 14 scenarios and 7 injected faults
pytest                                # 113 tests, about 4 minutes
```

`requirements.lock.txt` lists the exact versions used in development. On first run LanceDB may log `No existing dataset ... will be created`, which is harmless.

## Web interface

`nexus ui` opens a local web page. It has six screens:

| Screen | What it shows |
|---|---|
| Analyse | Choose stocks and the model, then follow each step live |
| Results | Verdict, trade plan, price chart, agent debate and highlighted evidence |
| Decide | Approve or reject with guidance, then record your order |
| Track | Positions, follow-up alerts and the decision journal. Moves simulated time forward by a week |
| Messaging | Preview of Telegram and WhatsApp briefings. Nothing is sent, and WhatsApp is not built yet |
| How it works | The steps, the verdicts and the limits |

There is no login, so the server accepts connections from your own computer only. Do not expose it to a network. It always uses the synthetic data, and keeps its sessions in `var/ui`, apart from the command line's. Approval clocks pause while an analysis runs. Use `--port` to change the port. Example screens are in [samples/screenshots](samples/screenshots).

## Reviewing the project

1. Read [the demo transcript](samples/outputs/demo_transcript.txt): a scan, approvals, refusals and two weeks of position tracking.
2. Read [the evaluation report](samples/outputs/evaluation_report.md): expected and actual verdicts, and what happened to each injected fault.
3. Read [one full decision trace](samples/outputs/decision_trace_CYGN.json): evidence, tool calls, debate and verdict for a vetoed trade.
4. In the code, start with [graph.py](src/nexus/graph.py) (the workflow), then [core/risk.py](src/nexus/core/risk.py) (the arithmetic and invariants) and [safety/guards.py](src/nexus/safety/guards.py) (the citation audit).

The design documents are in [docs/](docs).

## Architecture

```mermaid
flowchart TD
    MD[Market data MCP server] --> SC[Scanner]
    SC --> BT[Backtest]
    BM[Backtest MCP server] --> BT
    BT --> RK[Risk engine]
    RK --> GR[Grounding: filings, events, precedents]
    GR --> SP[Playbook Specialist]
    SP <-->|bounded ReAct, read-only tools| MD
    SP --> CH[Adversarial Challenger]
    CH -->|contested| RB[One rebuttal]
    CH -->|agreed| AR[Arbitrator]
    RB --> AR
    AR --> AU[Citation audit and invariants]
    AU --> LE[Ledger writer]
    SC & BT & RK -->|early veto| LE
    LE -->|keep or downgrade| NO[Notifier]
    NO --> HU{Human approval}
    HU -->|approved| EX[Human places the order, then records the fill]
    EX --> LC[Lifecycle monitor]
```

`NexusRuntime.scan()` acts as the supervisor: it screens the universe, then runs one checkpointed LangGraph thread per candidate. Only the Specialist, Challenger, Rebuttal and Arbitrator steps call a model. Everything else is ordinary Python.

| Design element | Where it lives |
|---|---|
| Trend gate; VCP, HTF, EP, CB and MB setups | `core/screening.py` |
| Sizing, stops, portfolio caps, monotonic risk rule | `core/risk.py` |
| Walk-forward backtest | `core/backtest.py` |
| Trims, add-ons, time-stops, trailing exits | `core/lifecycle.py` |
| Agent trio and playbook rubrics | `agents/claude.py`, `agents/nemotron.py`, `agents/prompts.py`, `agents/trio.py` |
| Offline stand-in for the trio | `agents/offline.py` |
| Evidence packet, tool scope, freshness checks | `agents/evidence.py` |
| MCP servers (tools, resources, prompts) | `mcp_servers/` |
| Store 1 filings, Store 2 patterns, Store 3 precedents | `stores/` |
| Shadow ledger, positions, override journal | `memory/ledger.py` |
| Escalation triggers, kill switch, injection checks | `safety/` |
| Safety Plan metrics, scenarios, fault injection | `evaluation/` |
| Local web interface | `ui/` |

### Setups

| Code | Setup | Playbook |
|---|---|---|
| VCP | Volatility Contraction Pattern | Minervini |
| HTF | High Tight Flag | Qullamaggie |
| EP | Episodic Pivot | Qullamaggie |
| CB | Consolidation Breakout | Qullamaggie |
| MB | Momentum Burst | Bonde |

### Why bounded ReAct and not Tree of Thought

The output is one of three labels and each rubric is a fixed checklist, so the work is verification, not search. The Specialist runs a single chain with at most six tool steps. Deliberation happens inside the model through adaptive thinking, which leaves one auditable trace per decision.

### Safety controls

| Risk | Control |
|---|---|
| Fabricated evidence | Every quote must be a verbatim passage of the evidence packet, or the trade is vetoed |
| Invented numbers | Agent schemas have no field for prices or sizes, and any numeral in the rationale must appear in the evidence |
| Reasoning adds risk | Verdicts can only keep, halve or remove a position. An independent check engages the kill switch on violation |
| One-sided reasoning | Challenger, one rebuttal, neutral Arbitrator |
| Stale data or price drift | Freshness filters, alert expiry, and a fresh quote and limit check at approval |
| Prompt injection | Retrieved text is wrapped as untrusted and suspicious text escalates the signal |
| Memory poisoning | Only code writes to Store 3, and each record is checked against a digest kept in SQLite |
| Automation bias | Escalated signals can't be approved without a written reason |
| Any crash or outage | The run ends in a veto |

## Usage

Run `nexus seed` once before the first scan. The default mode is `shadow`, which logs verdicts but sends nothing. Use `assisted` for briefings and approvals.

```powershell
nexus seed
nexus --mode assisted scan
nexus --mode assisted pending
nexus --mode assisted approve FLUX-20261120
nexus fill FLUX-20261120 --price 51.26 --shares 390        # after you place the order yourself
nexus --mode assisted --as-of 2026-12-04 monitor           # --as-of moves the synthetic clock forward
nexus act A-1a2b3c --done                                  # or: --skip --reason "why"
nexus --as-of 2026-12-04 backfill
nexus metrics
nexus trace FLUX-20261120
nexus kill on --reason "data looks wrong"                  # also: off, status
```

Briefings expire after 15 to 60 minutes, depending on the playbook. If a signal goes stale or expires, scan again: it gets a new ID ending in `-R2`.

**Kill switch:** it pauses *all* alerts, including stop-loss alerts. Always keep real stop orders at your broker.

## Configuration

Copy `.env.example` to `.env`. Trading rules are not settings: they are frozen in `StrategyRules` in `config.py`.

### Claude

```powershell
ant auth login                        # or set ANTHROPIC_API_KEY in .env
nexus --reasoner claude --mode assisted scan
```

This uses `claude-opus-5-5` with adaptive thinking, and server-side fallback if a request is declined. Each candidate that reaches the agents makes at least three billed calls, plus one per tool step. To score Claude on the scenarios, run `nexus --reasoner claude evaluate`.

### Nemotron on your own machine

This needs no API key, and prompts never leave your computer. Install [Ollama](https://ollama.com), then:

```powershell
ollama pull nemotron-3-nano:4b
nexus --reasoner nemotron demo        # five candidates; add --full for all of them
```

The default 4B model is about a 3 GB download. The 30B model (`nemotron-3-nano:30b`, about 23 GB on disk and 25 GB of memory) argues more thoroughly but is much slower on a laptop. Choose it in the web interface, or set `NEXUS_OLLAMA_MODEL=nemotron-3-nano:30b`. The 4B model reached the expected outcome in [10 of 14 scenarios](samples/outputs/evaluation_nemotron_4b.md), and all four misses were too lenient. In a smaller test, the 30B model was too cautious on good trades.

To make Nemotron the default reasoner, set `NEXUS_REASONER=nemotron` in `.env`. The model name, context window, thinking and time limit are the `NEXUS_OLLAMA_*` and `NEXUS_LATENCY_BUDGET_SECONDS` settings in `.env.example`.

- **Speed:** expect a few minutes per candidate on a laptop CPU. The time limit is 900 seconds per candidate, against 300 for the other reasoners.
- **Quotes:** the model picks quotes from a list of real passages. This stops misquoting, but it can still pick an irrelevant passage or reason badly about a real one, and the audit does not catch that.
- **Expiry:** approval windows start when each briefing is sent, so early briefings can expire during a long scan. Scan again to get a fresh one. The demo holds this clock still.

### Other services

| Service | How to enable it |
|---|---|
| Semantic embeddings | `pip install -e ".[embeddings]"` and `NEXUS_EMBEDDER=bge` (about a 1.2 GB download), then `nexus seed` again with a new `NEXUS_VAR_DIR` |
| Qdrant server | `docker compose up -d` and `QDRANT_URL=http://localhost:6333`. Needed to run several `nexus` processes at once |
| Telegram | Set the token and chat ID, `NEXUS_NOTIFIER=telegram`, then `nexus --mode assisted telegram` for chat commands |
| Discord | Set the webhook URL and `NEXUS_NOTIFIER=discord` (outgoing only) |
| Remote MCP servers | Set `NEXUS_MCP_TOKEN`, run `python -m nexus.mcp_servers.market_data --transport streamable-http`, and set the two `NEXUS_*_MCP_URL` values. Use TLS if it leaves your machine |
| Live data | `NEXUS_DATA_SOURCE=live`, Alpaca keys, `NEXUS_SEC_USER_AGENT`, and `NEXUS_INPUTS_DIR` pointing to a folder with your own `universe.json` (same format as the sample), then `nexus seed` |

## Status and limitations

**Tested only against local fakes, never the real service:** the Claude API, Telegram, Discord, Alpaca and SEC EDGAR. The BGE model, a Qdrant server and S3 storage have not been run at all.

- **The evaluation does not measure trading performance.** Outcomes were chosen by the data generator, and the offline reasoner matches phrases written alongside the scenarios. A perfect score means the pipeline and guardrails work, nothing more.
- **Many thresholds are choices made during implementation.** The documents fix the $20,000 position, the 5% stop and the anti-averaging rule. Sector, heat and drawdown caps, add-on and trim levels, time-stops and expiry times are assumptions to review in `config.py`.
- **Live history is short.** The live backtest mines about 500 days of your watchlist, which is survivorship-biased and often too small. Thin samples are escalated, not vetoed.
- **Live mode has no event calendar.** Every live signal is escalated with a reminder to check earnings and event dates.
- **Screening uses daily bars,** so pre-market gaps and opening-range moves are approximated from the day's bar.

### Where the documents disagree

| Topic | Choice made |
|---|---|
| A failed model call or audit: fall back to the plan, or veto? | Veto (Safety Plan and architecture section 6.5) |
| Store numbering differs in the Tree of Thought document | Architecture numbering: 1 filings, 2 patterns, 3 precedents |
| Risk engine before or after the agents? | Before, as in the Rationale. The verdict is then applied by code |
| Alert dispatch listed as a model tool | Not exposed to agents, because the Safety Plan limits them to read-only tools |
| Hosted backtest at `mcp-api.trader.dev` | A local server with the same role. A remote one must offer the same `run_backtest` and `find_analogs` tools |

## Project layout

```
docs/               design documents
report/             final report (PDF) and the script that builds it
samples/inputs/     synthetic bars, news, filings, events, expected verdicts
samples/screenshots/ example screens of the web interface
samples/outputs/    demo transcript, evaluation report, decision trace
src/nexus/          application code
tests/              core, safety, workflow and integration tests
var/                local stores and ledger (created at run time, not committed)
```

To add a playbook, add a rubric in `agents/trio.py` and a detector in `core/screening.py`. The number of agents stays at three.
