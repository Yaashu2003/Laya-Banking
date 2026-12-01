# Laya Banking — Laya Test decision desk

A Streamlit and FastAPI prototype for payment operations and customer ticket review. Payments and tickets are separate queues. The dashboard shows routing confidence, lets an operator accept or reject a route, and provides a wording what-if for tickets.

## Required tools

- **Python 3.12** (3.11+ may work; 3.12 is the project-tested target)
- **Git** for source control
- **PowerShell 7 or Windows PowerShell** on Windows; Bash on macOS/Linux
- Internet access for installing Python packages and, in live mode, downloading Laya model weights

No separate “LayaX” desktop application is needed. Laya is installed as a Python dependency from `requirements.txt`. A Hugging Face account/token may be needed if the Laya package's model weights are gated in your region/account. The dashboard can run with the local stand-in if live weights are unavailable.

## Install and run (Windows)

```powershell
cd ds
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
.\run.ps1
```

The launcher starts the API at `http://127.0.0.1:8000`, waits for `/health`, then starts Streamlit at `http://localhost:8501`. It tries Laya first and falls back to the stand-in if model loading fails. Startup diagnostics are saved to `runtime\api-error.log`.

To force offline mode:

```powershell
$env:DS_ADAPTER = "mock"
.\run.ps1
```

To require the live Laya model without fallback:

```powershell
$env:DS_ADAPTER = "laya"
.\run.ps1
```

`DS_API` can point the dashboard at a different API URL. The default is `http://127.0.0.1:8000`.

## macOS/Linux

```bash
cd ds
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
./run.sh
```

Set `DS_ADAPTER=auto` to try Laya, `DS_ADAPTER=laya` to require it, or `DS_ADAPTER=mock` for offline mode.

## Main areas

- **Overview:** historical attention queue and shared transaction-flow KPIs.
- **Operations:** separate payment-review and ticket-routing queues. Ticket analysis includes department, next action, urgency, and confidence; reviewer actions are saved to the API case history.
- **Transaction Lab:** one app-wide transaction-flow control, rate selection, and rule impact case study.
- **Learning:** daily outcomes, three reference versions, candidate training, promotion/rollback, team feedback, and CSV download/upload.

The provided payment CSV and generated flow are synthetic. They are suitable for product walkthroughs, not live banking decisions. Do not upload real customer information to this prototype.

## Project layout

```text
ds/
  app/         FastAPI routes, policy, Laya adapter, case store
  ui/          Streamlit dashboard
  assets/      embedded transaction and rule visualizations
  data/        synthetic payment, ticket, and reference data
  models/      three reference versions and registry
  scripts/     data generation and evaluation tools
  tests/       API and policy tests
```
