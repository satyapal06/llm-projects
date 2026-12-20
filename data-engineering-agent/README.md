# Data Engineering Agent

A LangGraph agent that investigates customer data quality using Gemini and
versioned, unit-testable Python tools.

## Layout

- `src/agent/`: production package
- `data/`: local datasets
- `tests/unit/`: pytest unit tests
- `pyproject.toml`: package metadata and tool configuration

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env`, or leave it unset to enter it securely in the
console when a Gemini-powered command starts. Interactive entry is hidden and
the key is not saved. For non-interactive runs, set `GOOGLE_API_KEY` or
`GEMINI_API_KEY` in the process environment.

Run the interactive agent:

```bash
data-engineering-agent
```

## Test

```bash
.venv/bin/python -m pytest
```

## Runnable commands

```bash
data-engineering-agent
run-tools
run-agent-tool
run-data-quality
run-investigation
run-gemini
```
