### 🌐 Multi-Language Support

**English** | [Русский](./translations/ru/README.md)

# GeoAgent

GeoAgent is the AI assistant built into [GeoView](https://github.com/geo-kit/GeoView) to streamline your workflows.

## What it can do

| Tool | What happens |
|---|---|
| `find_reservoir_models` | Lists sub-directories and `.DATA` / `.hdf5` files in one directory. Reads no file contents. |
| `load_model_in_geoview` | Opens a model in GeoView |
| `run_simulation_in_geoview` | Runs simulation using JutulDarcy simulator |
| `prepare_optimization_in_geoview` | Requests and fills in NPV optimization parameters and opens the Optimization tab |

## Reservoir workflows

One assistant also provides two controlled calculation workflows for a loaded
ECLIPSE `.DATA` model:

- **Forecast:** choose a calendar horizon, continue the final scheduled controls,
  or request supported well closures, injection rates and producer BHP changes.
  Review the draft and explicitly confirm before calculation. The published
  forecast appears in GeoView; follow-up questions use the saved results.
- **Optimization:** compare constant producer BHP targets (`bhp_grid` or
  `bhp_refine`), or optimize monthly BHP, injection rates and producer oil rates
  (`bhp_adjoint`) for cumulative oil or discounted NPV. Supply the objective,
  horizon, bounds and any required economics. Review the approval card before
  calculation; results are reported in chat and controls are not applied to the deck.

Examples: "Prepare a three-month forecast with the final controls unchanged";
"Compare PROD1 BHP from 395 to 410 bar for field cumulative oil over one month".
Filling GeoView's optimization form and running a Workflow optimization remain
separate actions. Ordinary simulation still runs the original schedule in GeoView.
Finding and loading `.hdf5` models remains supported by the basic GeoView tools.

An active workflow keeps its own tools and state until completion or an explicit
handoff. The basic tools are never available inside a computational workflow.

## Data access

Basic tools browse directory names and publish GeoView commands. Calculation
workflows additionally read the loaded deck and its INCLUDE files and execute
bundled calculation code through JutulDarcy. They write results in GeoView's
artifact directory; they do not overwrite source decks or execute model-generated
shell commands or scripts.

## Getting started

GeoView launches and stops the agent for you, so the install steps live with it:
**[Enabling the chat](https://github.com/geo-kit/GeoView#enabling-the-chat-geoagent)**.

Clone it next to GeoView; that is where GeoView looks by default:

```
your-workspace/
├── GeoView/
└── GeoAgent/
```

Anywhere else works too, as long as `GEOVIEW_AGENT_DIR` points at it.

Install the agent's Python dependencies in its own `.venv`. Calculations require
Julia and the JutulDarcy dependencies of the Python `jutuldarcy` package; its first
initialization may need package downloads. Optimization also uses the Julia project
shipped with GeoCode (`geocode/bin/Project.toml`), either in a sibling GeoCode checkout
or installed in GeoView's Python environment. GeoView supplies that interpreter via
`GEOKIT_GEOVIEW_PYTHON`. Prepare GeoView/GeoCode's Julia project using their installation
instructions before calculating. No Julia initialization occurs when the graph is imported.

## Configuration

| Variable | Purpose |
|---|---|
| `GEOAGENT_MODEL` | `provider:model`. Providers: `openai`, `lmstudio`, `ollama`. GeoView sets this from its own flags. |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | OpenAI or any OpenAI-compatible endpoint. |
| `LMSTUDIO_BASE_URL`, `LMSTUDIO_API_KEY`, `LMSTUDIO_MODEL` | LM Studio's local server. |
| `OLLAMA_BASE_URL` | Ollama. |
| `GEOVIEW_RESULT_DIR` | Where to deliver requests. Set by GeoView. |
| `GEOAGENT_MODEL_ROOTS` | Optional allow-list of directories, `os.pathsep` separated. |

See `.env.example` for an example of configuration.

## How it communicates with GeoView

GeoView and the agent are separate processes and pass work through a shared
directory rather than an API. The agent writes a manifest, then publishes a pointer to
it:

```
<GEOVIEW_RESULT_DIR>/results/<run_id>/result.json   # what to do, and with what
<GEOVIEW_RESULT_DIR>/results/latest.json            # {"run_id": ...}, written last
```

GeoView checks that pointer once a second and routes the manifest by its `type` field.
Writing the pointer last keeps GeoView from picking up a half-finished request.

Basic requests retain the types `load_model`, `run_simulation`, and
`optimization_setup`. Forecasts publish `field_states` with the validated states
artifact and source identity. Publications carry the owning conversation's
`thread_id`; GeoView rejects publications from another conversation. Optimization
uses the existing approval/resume protocol and reports its result in chat.
Update GeoView together with this agent: the public profile now sends structured
`runtime_context` rather than the old text-only preamble.

To add a capability, add a `type` on both sides.

## Development

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From this directory:

```bash
uv venv && uv pip install -e . --group dev
pytest
ruff check . && ruff format --check .
```

To work on the agent itself, run it under LangGraph Studio instead of letting GeoView start it.
This is the one case where `GEOVIEW_RESULT_DIR` is yours to set: GeoView normally sets it on the
agent process, and nothing does here, so the publishing tools refuse to act without it:

```bash
export GEOVIEW_RESULT_DIR=/path/to/GeoView/.agent_runtime
langgraph dev --host 127.0.0.1 --port 2024 --no-browser --no-reload --allow-blocking
```

`--allow-blocking` is not optional — the tools make synchronous calls and the dev server aborts
runs without it. `graph.py` is loaded by path from `langgraph.json`, so it must use absolute
imports (`from GeoAgent.configuration import ...`).

## Need more features?

GeoAgent provides basic GeoView actions and controlled reservoir workflows.
For advanced capabilities — such as automated code generation and execution based on user prompts — please contact us to request access.
