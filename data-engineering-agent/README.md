# Data Engineering Agent

Read-only customer data quality investigations using Gemini, LangChain and LangGraph.

## Setup (Python 3.12+)

From this project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
cp .env.example .env
```

Set GEMINI_MODEL (an exact supported model ID available in AI Studio) and optionally DATA_FILE_PATH in .env. Set GOOGLE_API_KEY or GEMINI_API_KEY in the environment, or leave the key blank for a hidden interactive prompt. The prompted key is not written to disk. Non-interactive commands require a configured key. Never commit credentials. Use synthetic or
approved data; aggregate tool evidence is sent to Gemini.

```bash
data-engineering-agent
python -m pytest -v
run-tools
run-agent-tool
run-data-quality
run-investigation
run-gemini
```

The CLI retains conversation context in RAM using a unique thread ID. /new starts
a clean conversation. History is lost on exit; it is not durable production storage.
Reports are validated, versioned JSON in reports/ (ignored by Git).
A fresh lazy dataset snapshot is shared by tools within each AgentService invocation.
Use AgentService for graph invocation, or explicitly pass RunContext to the compiled graph.

## Architecture

- config.py: explicit application configuration
- tools/: six deterministic checks, aggregate results, local dataset snapshot
- graph.py: assistant/tool loop and structured report node, injectable LLM
- models/: Pydantic report contract
- nodes/: deterministic report assembly plus optional Gemini structured narrative
- service.py: invocation limits, thread IDs and JSON persistence
- tests/unit/: isolated offline tests

Reports count duplicate occurrences beyond the first, not all members of duplicate groups.
Finding counts may overlap; do not sum them to infer distinct affected records.
Partial checks cannot produce PASS; missing evidence is reported as UNKNOWN unless
confirmed HIGH/CRITICAL findings justify FAIL. Optional narrative failure does not
discard deterministic reports. Email validation checks format, not deliverability.
Age-range validation includes missing/invalid ages; rules are illustrative.
All six check outputs are validated against strict Pydantic result contracts before
being accepted as evidence. The report also validates them against snapshot
metadata and checks consistency between results. Invalid individual checks are
excluded (with limitations); contradictory evidence or no usable evidence yields
no report. Customer rule definitions remain customer-specific until dataset
selection is introduced.

## Reproducibility

The included requirements.lock.txt records the complete Python 3.12 Linux test environment.
For that target, install with `python -m pip install -e ".[test]" -c requirements.lock.txt`.
For macOS, validate the same constraints locally; platform-specific dependencies may need adjustment.
Refresh the lock after deliberate dependency updates. Do not commit generated reports or secrets.

## Security

If a key was ever committed, revoke and replace it before cleaning repository history.
Removing .env from tracking alone does not erase prior commits. Follow GitHub's
sensitive-data-removal documentation and coordinate any history rewrite.
