# Multi-Agent Data Analytics System

FastAPI + Streamlit + LangGraph + local Ollama models + SQLite.

## Authentication and user setup

The API stores authorized users and per-user conversation history in the
separate `data/auth.sqlite3` database. Passwords are stored as Argon2 hashes.
Access tokens are signed JWTs and are kept by Streamlit in session state only.
Create a user interactively:

```powershell
python -m scripts.create_user
```

For stable tokens across API restarts, set `JWT_SECRET_KEY` in the API process
environment to a randomly generated secret of at least 32 bytes. For example:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

`JWT_ACCESS_TOKEN_MINUTES` defaults to 30. The development fallback uses a
process-local random key, so tokens issued without a configured key expire when
FastAPI restarts.

The read-only analytics database is stored at `data/northwind.db`; override
`DATABASE_PATH` only when intentionally using another project-root-relative or
absolute location. `AUTH_DATABASE_PATH` controls the separate user/history DB.

## Architecture

- LangGraph calls one lifecycle-managed stdio MCP server through a reusable
  `ClientSession`.
- The internal MCP surface contains only `get_approved_schema` and
  `execute_validated_read_query`; database access remains read-only and
  policy-validated.
- Agent 5 is followed by one `UnifiedOutputEvaluator`. It combines deterministic
  checks, semantic quality judgment, security filtering, redaction, and the
  final sanitized response payload.
- Reports can be regenerated at most twice. Security violations block without
  regeneration.
- Clarification pauses are checkpointed. The API returns a thread ID, screens
  the answer, and resumes the same LangGraph thread at Agent 1.
- FastAPI returns additive safe execution-trace metadata. Streamlit displays
  it in a collapsed expander and renders charts locally with `ChartTool`.
- Analytics, readiness, model, and history routes require a bearer token.
  Health remains public for process monitoring. The internal MCP server uses
  stdio only and is not exposed as an HTTP endpoint.
- Completed responses may include the final executed SQL. It is not returned
  for clarification, security review/block, or failure responses. Streamlit
  displays it collapsed and can download a complete in-memory PDF report.
  The PDF renders a chart from the returned rows and prints recommendation
  actions, rationales, and priorities instead of showing the priority alone.

## Run locally

Start FastAPI:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start Streamlit in another terminal:

```powershell
streamlit run app.py
```

Install the requirements before creating users or starting the applications:

```powershell
python -m pip install -r requirements.txt
```

## Internal MCP server

The stdio server is managed by FastAPI for the application lifetime. To run it
standalone for development:

```powershell
python mcp_server.py
```

It exposes only the two internal tools described above. No HTTP MCP endpoint
is mounted by FastAPI.

## Focused tests

```powershell
python -m pytest tests\test_auth.py tests\test_history.py tests\test_report_export.py tests\test_sql_visibility.py tests\test_database_location.py tests\test_api.py tests\test_mcp_server.py tests\test_unified_evaluator.py tests\test_clarification_checkpoint.py tests\test_safe_trace.py tests\test_chart_presentation.py tests\test_sql_intent_alignment.py tests\test_schema_policy.py -q
python -m tests.test_db_manager
```
