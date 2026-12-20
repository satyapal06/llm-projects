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
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`, then run:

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
