"""Run: DS_ADAPTER=mock pytest -q   (uses the mock so no weights are needed; the same tests should hold for live Laya, apart from exact numbers)"""
import os; os.environ.setdefault("DS_ADAPTER", "mock")
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app)
CASES = {x["case"]: x for x in c.get("/cases").json()["cases"]}


def ev(case, **kw): return dict(attrs={**CASES[case]["attrs"], "is_credit": 0}, summary=CASES[case]["text"], **kw)


def test_health(): assert c.get("/health").json()["status"] == "ok"


def test_decide_ticket_three_questions():
    r = c.post("/decide/ticket", json={"text": "I was charged twice for my card fee"}).json()
    assert set(r["answers"]) == {"department", "action", "urgency"}
    for a in r["answers"].values(): assert abs(sum(a["probabilities"].values()) - 1) < 1e-3


def test_custom_options_need_no_training():
    r = c.post("/decide/ticket", json={"text": "my debit card was stolen", "questions": [], "custom": {"question": "Which team?", "options": {"Cards": "lost stolen debit card", "Loans": "emi interest"}}}).json()
    assert r["answers"]["custom"]["choice"] in ("Cards", "Loans")


def test_each_story_flips_at_least_once():
    for k in "ABC":
        s = c.post("/counterfactual/story", json={**ev(k), "case": k}).json()
        assert any(x.get("flipped") for x in s["steps"][1:]), k


def test_smallest_flip_ranked_and_counted():
    for k in "ABC":
        r = c.post("/counterfactual/smallest-flip", json=ev(k)).json()
        assert r["found"] > 0 and r["usage"]["requests"] > 10
        sizes = [len(x["changes"]) for x in r["top"]]; assert sizes == sorted(sizes)


def test_unchanged_event_reproduces_itself():
    a = c.post("/counterfactual", json=ev("A")).json(); b = c.post("/counterfactual", json=ev("A")).json(); assert a["p_risk"] == b["p_risk"]


def test_metrics_endpoints():
    for u in ("/metrics/tickets", "/metrics/anomaly", "/metrics/confidence?question=decision", "/timeline?scenario=burst", "/counterfactual/golden"):
        assert c.get(u).status_code == 200, u


def test_timeout_falls_back_to_review():
    t = c.get("/timeline?scenario=normal&timeout=true").json()
    assert all(e["outcome"] == "review" for e in t["events"] if e["timed_out"])


def test_thresholds_move_outcomes():
    a = c.get("/timeline?scenario=normal&approve_below=0.05").json()["kpi"]["automation_rate"]
    b = c.get("/timeline?scenario=normal&approve_below=0.5").json()["kpi"]["automation_rate"]; assert a != b
