# Decision Desk, powered by Jev

An operations console for payment and customer-ticket work at a bank. Payments and tickets use separate queues. Jev provides a stand-in reading and confidence until the real decision service is connected.

## Run on Windows

```powershell
python -m pip install -r requirements.txt
.\run.ps1
```

Run from `ds`. The launcher starts FastAPI at `http://127.0.0.1:8000`, checks `/health`, then starts Streamlit at `http://localhost:8501`. It tries the Jev adapter and falls back to the local stand-in when unavailable. Startup errors are written to `runtime\api-error.log`.

Use `$env:DS_ADAPTER="mock"` before launch for offline mode, or `laya` to require the live model. Python 3.11+, Git, and PowerShell are required. macOS/Linux can use `./run.sh` after installing `requirements.txt`.

## Workspace

- **Ticket desk:** live case lanes, routing department/action/urgency with confidence, accept/reject/escalate/reroute/note actions, ticket wording comparison, and customer history.
- **Blocked:** blocked payment reasons, user counts and values, release with a note, and account watch/hold/freeze/contact actions.
- **Pipeline:** six-stage health and timing view.
- **Simulator:** deterministic batch stream at 3–50 items per second, transactions/tickets/mixed, scenarios, reviewer capacity, outcomes, and latest decisions. Work feeds the ticket and blocked queues.
- **Reports and learning:** daily summaries, three reference versions, candidate training, approval, rollback, feedback, and CSV tools.
- **Audit log:** durable human action history with filters and CSV export.

Sample records and live stream traffic are synthetic. Do not use this prototype to make production banking decisions or upload real customer information.

## Architecture

FastAPI and SQLite provide ticket, blocked-payment, and audit endpoints. Streamlit renders the operator console. The current model adapter is isolated in `app/adapters.py`; replace the `JevClient` adapter without changing the UI pages. Version artifacts are under `models/`. Runtime databases, logs, and generated caches are excluded from Git.
