"""
FastAPI backend for the Intelligent Call Prioritization System.

Run from the project directory:

    python -m uvicorn app:app --host 0.0.0.0 --port 8010

Or:

    python app.py
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

import joblib
import pandas as pd

app = FastAPI(title="Intelligent Call Prioritization System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    model = joblib.load("models/XGBoost.pkl")
    scaler = joblib.load("models/scaler.pkl")
except Exception:
    model = None
    scaler = None


class CallIn(BaseModel):
    callerName: Optional[str] = None
    phone: Optional[str] = None
    category: str = "customer_support"
    severity: int = 3
    vulnerable: str = "no"
    vip: str = "no"
    waitMins: int = 0
    location: Optional[str] = None
    summary: Optional[str] = None


class ResolveCallIn(BaseModel):
    callerId: Optional[str] = None
    name: Optional[str] = None
    problem: str = ""
    problemType: str = "other"
    severity: int = 3
    waitMins: int = 0
    vulnerable: str = "no"
    vip: str = "no"


def _baseline_score(call: CallIn) -> int:
    sev = max(1, min(int(call.severity), 5))
    wait_mins = max(int(call.waitMins), 0)

    sev_points = sev * 12
    wait_points = min(18, round(wait_mins * 1.2))
    vulnerable_points = 14 if call.vulnerable == "yes" else 0
    vip_points = 10 if call.vip == "yes" else 0

    return min(100, sev_points + wait_points + vulnerable_points + vip_points)


def _bucket_from_score(score: int) -> str:
    if score >= 80:
        return "High"
    if score >= 50:
        return "Medium"
    return "Low"


def _category_for_problem_type(problem_type: str) -> str:
    pt = (problem_type or "other").lower().strip()
    if pt == "billing":
        return "billing"
    if pt == "technical":
        return "technical"
    return "customer_support"


def _resolution_suggestions(
    call: CallIn, problem: str, problem_type: str, priority: str
) -> list[str]:
    p = (problem or "").lower()
    pt = (problem_type or "other").lower().strip()
    steps: list[str] = []

    if priority == "High":
        steps.append(
            "Treat as urgent: resolve on first contact if possible, or escalate to a senior agent within 15 minutes."
        )
    elif priority == "Medium":
        steps.append(
            "Give a clear owner and deadline (e.g. 24 hours); send a written recap after the call."
        )
    else:
        steps.append(
            "Start with the knowledge base and standard runbooks before offering callbacks."
        )

    if pt == "billing" or any(
        k in p for k in ("bill", "charge", "refund", "payment", "invoice")
    ):
        steps.append(
            "Verify identity (account ID, callback number) before discussing balances or refunds."
        )
        steps.append(
            "Pull billing history; walk through line items and the formal dispute path if needed."
        )
    if pt == "technical" or any(
        k in p for k in ("error", "login", "password", "app", "crash", "slow", "bug")
    ):
        steps.append(
            "Capture exact error text, app or browser version, and device type for engineering."
        )
        steps.append(
            "Try safe tier-1 steps (cache clear, reinstall, password reset) from your technical runbook."
        )
    if pt == "complaint":
        steps.append(
            "Acknowledge feelings without debating; focus on concrete fixes you can offer today."
        )
        steps.append(
            "Log a complaint ticket with a verbatim summary and the remedy you proposed."
        )
    if call.vulnerable == "yes":
        steps.append(
            "Vulnerable-caller flag: use plain language, confirm understanding, offer a warm transfer to specialists if required."
        )
    if call.vip == "yes":
        steps.append("VIP account: apply expedited handling and note tier in the CRM.")

    if len((problem or "").strip()) < 8:
        steps.append(
            "Ask what “resolved” looks like for them (refund, replacement, information, or escalation)."
        )

    seen: set[str] = set()
    out: list[str] = []
    for s in steps:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def get_priority(prob: float) -> tuple[int, str]:
    score = int(prob * 100)
    if score >= 80:
        return score, "High"
    if score >= 50:
        return score, "Medium"
    return score, "Low"


@app.get("/")
def serve_frontend():
    return FileResponse("appp.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/score")
def score(call: CallIn):
    score_value = _baseline_score(call)
    return {"score": score_value}


@app.post("/predict")
def predict(call: CallIn):
    score_value = _baseline_score(call)
    return {"score": score_value, "priority": _bucket_from_score(score_value)}


def _build_resolve_response(body: ResolveCallIn) -> dict:
    call = CallIn(
        callerName=body.name,
        phone=body.callerId,
        category=_category_for_problem_type(body.problemType),
        severity=body.severity,
        vulnerable=body.vulnerable,
        vip=body.vip,
        waitMins=body.waitMins,
        summary=body.problem,
    )
    score_value = _baseline_score(call)
    priority = _bucket_from_score(score_value)
    actions = _resolution_suggestions(call, body.problem, body.problemType, priority)

    cid = (body.callerId or "").strip() or "—"
    nm = (body.name or "").strip() or "Caller"
    log_template = (
        f"Resolution log — {nm} ({cid})\n"
        f"Issue type: {body.problemType}\n"
        f"Summary: {(body.problem or '').strip()}\n"
        f"Handling priority: {priority} (score {score_value})\n"
        f"Actions taken:\n- \n"
        f"Outcome / next step:\n"
    )

    return {
        "score": score_value,
        "priority": priority,
        "suggested_actions": actions,
        "resolution_log_template": log_template,
    }


@app.post("/resolve-call")
def resolve_call(body: ResolveCallIn):
    return _build_resolve_response(body)


@app.post("/api/resolve-call")
def resolve_call_api_alias(body: ResolveCallIn):
    return _build_resolve_response(body)


@app.get("/metrics")
def metrics():
    if model is None or scaler is None:
        return {"modelLoaded": False}

    df = pd.read_csv("data/processed/X_test.csv")
    X_scaled = scaler.transform(df)
    probs = model.predict_proba(X_scaled)[:, 1]

    scores = (probs * 100).astype(int)
    buckets = ["High" if s >= 80 else "Medium" if s >= 50 else "Low" for s in scores]

    total = int(len(scores))
    return {
        "modelLoaded": True,
        "total": total,
        "high": int(sum(1 for b in buckets if b == "High")),
        "medium": int(sum(1 for b in buckets if b == "Medium")),
        "low": int(sum(1 for b in buckets if b == "Low")),
    }


@app.get("/call-list")
def generate_call_list():
    if model is None or scaler is None:
        raise HTTPException(
            status_code=500,
            detail="Model files not loaded. Check models/ path.",
        )

    df = pd.read_csv("data/processed/X_test.csv")
    X_scaled = scaler.transform(df)
    probs = model.predict_proba(X_scaled)[:, 1]

    df["probability"] = probs

    scores, buckets = [], []
    for p in probs:
        s, b = get_priority(p)
        scores.append(s)
        buckets.append(b)

    df["priority_score"] = scores
    df["priority_bucket"] = buckets
    df = df.sort_values(by="priority_score", ascending=False)

    top = df.head(20).reset_index(drop=True).copy()
    if "name" not in top.columns:
        top["name"] = [f"Customer {k + 1}" for k in range(len(top))]
    if "caller_id" not in top.columns:
        top["caller_id"] = [f"CID-{42000 + k:04d}" for k in range(len(top))]

    return top.to_dict(orient="records")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8010"))
    print()
    print(f"  Open:  http://127.0.0.1:{port}/")
    print(f"  Ctrl+C to stop.")
    print()
    uvicorn.run("app:app", host=host, port=port, reload=True)
