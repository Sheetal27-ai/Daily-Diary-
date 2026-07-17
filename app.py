"""
FastAPI backend for the Intelligent Call Prioritization System.

Run from the project directory:

    python -m uvicorn app:app --host 0.0.0.0 --port 8010

Or:

    python app.py
"""
from __future__ import annotations

import io
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

import joblib
import numpy as np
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

# Feature columns the model was trained on (same order as the processed training data)
try:
    FEATURE_COLS = list(pd.read_csv("data/processed/X_train.csv", nrows=0).columns)
except Exception:
    FEATURE_COLS = []

# Columns of a raw Bank Marketing CSV (data/data.csv format); "y" is optional and ignored
RAW_NUMERIC = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
RAW_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
RAW_COLUMNS = RAW_NUMERIC + RAW_CATEGORICAL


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


MEDIUM_THRESHOLD = 50


def _clamp_threshold(threshold: int) -> int:
    """High-priority threshold from the dashboard slider (50–95); Medium always starts at 50."""
    return max(MEDIUM_THRESHOLD, min(int(threshold), 95))


def get_priority(prob: float, high_threshold: int = 80) -> tuple[int, str]:
    score = int(prob * 100)
    if score >= high_threshold:
        return score, "High"
    if score >= MEDIUM_THRESHOLD:
        return score, "Medium"
    return score, "Low"


def _require_model() -> None:
    if model is None or scaler is None or not FEATURE_COLS:
        raise HTTPException(
            status_code=500,
            detail="Model files not loaded. Check models/ and data/processed/ paths.",
        )


def _features_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw Bank Marketing rows into the scaled feature matrix the model expects.

    Mirrors the training preprocessing: 'unknown' -> missing -> mode/median,
    interaction features, one-hot encoding aligned to the training columns, then
    a single StandardScaler transform.
    """
    df = df[RAW_COLUMNS].copy()
    df = df.replace("unknown", np.nan)

    for col in RAW_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median = df[col].median()
        df[col] = df[col].fillna(0 if pd.isna(median) else median)
    for col in RAW_CATEGORICAL:
        df[col] = df[col].astype("string").str.strip().str.lower()
        mode = df[col].mode(dropna=True)
        if not mode.empty:
            df[col] = df[col].fillna(mode.iloc[0])

    # Customer interaction-history features (same formulas as datapreprocessing)
    df["total_contacts"] = df["campaign"] + df["previous"]
    df["contacted_before"] = (df["previous"] > 0).astype(int)
    df["previous_success"] = (df["poutcome"] == "success").astype(int)
    denom = df["pdays"].where(df["pdays"] >= 0, 0) + 1
    df["contact_intensity"] = df["campaign"] / denom
    df["engagement_score"] = df["previous"] * df["campaign"]
    df = df.replace([np.inf, -np.inf], np.nan).fillna({"contact_intensity": 0})

    # One-hot encode, then keep exactly the training columns (baseline categories
    # dropped in training are simply not selected; unseen categories become all-zero).
    encoded = pd.get_dummies(df, columns=RAW_CATEGORICAL)
    X = encoded.reindex(columns=FEATURE_COLS, fill_value=0).astype(float)
    return pd.DataFrame(scaler.transform(X), columns=FEATURE_COLS, index=X.index)


def _score_rows(X: pd.DataFrame, high_threshold: int, extra: Optional[pd.DataFrame] = None) -> list[dict]:
    """Score every row, rank by priority score, and return one record per customer."""
    probs = model.predict_proba(X[FEATURE_COLS])[:, 1]
    # Original upload columns as plain Python values (JSON-safe), one dict per row
    extra_rows = (
        extra.astype(object).where(pd.notna(extra), None).to_dict("records") if extra is not None else None
    )
    rows = []
    for i, p in enumerate(probs):
        s, b = get_priority(float(p), high_threshold)
        row = {
            "row": i + 1,
            "name": f"Customer {i + 1}",
            "caller_id": f"CID-{42000 + i:04d}",
            "probability": round(float(p), 4),
            "priority_score": s,
            "priority_bucket": b,
        }
        if extra_rows is not None:
            row.update(extra_rows[i])  # a "name" / "caller_id" column in the upload overrides the defaults
        rows.append(row)
    rows.sort(key=lambda r: (r["priority_score"], r["probability"]), reverse=True)
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    return rows


def _summary(rows: list[dict], high_threshold: int, source: str) -> dict:
    counts = {"high": 0, "medium": 0, "low": 0}
    for r in rows:
        counts[r["priority_bucket"].lower()] += 1
    return {
        "source": source,
        "threshold": high_threshold,
        "total": len(rows),
        "counts": counts,
        "customers": rows,
    }


def _load_test_set() -> pd.DataFrame:
    # data/processed/X_test.csv is already scaled by the preprocessing step: do not scale again.
    return pd.read_csv("data/processed/X_test.csv")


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
def metrics(threshold: int = 80):
    """Bucket counts for the built-in test set (905 customers)."""
    if model is None or scaler is None or not FEATURE_COLS:
        return {"modelLoaded": False}

    high = _clamp_threshold(threshold)
    summary = _summary(_score_rows(_load_test_set(), high), high, "test-set")
    return {"modelLoaded": True, "threshold": high, "total": summary["total"], **summary["counts"]}


@app.get("/call-list")
def generate_call_list(threshold: int = 80, limit: Optional[int] = None):
    """Every customer in the built-in test set, ranked (use ?limit=20 for only the top 20)."""
    _require_model()
    rows = _score_rows(_load_test_set(), _clamp_threshold(threshold))
    return rows[:limit] if limit else rows


@app.post("/score-csv")
async def score_csv(request: Request, threshold: int = 80):
    """Score an uploaded CSV sent as the raw request body (text/csv).

    Accepts either a raw Bank Marketing file (columns like data/data.csv, ';' or ','
    separated, 'y' optional) or an already-processed file with the 43 training
    feature columns (e.g. data/processed/X_test.csv, already scaled).
    """
    _require_model()
    high = _clamp_threshold(threshold)

    body = await request.body()
    if not body.strip():
        raise HTTPException(status_code=400, detail="The uploaded CSV is empty.")
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = body.decode("latin-1")
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read the CSV: {exc}")
    df.columns = [str(c).strip().strip('"').strip() for c in df.columns]
    if df.empty:
        raise HTTPException(status_code=400, detail="The uploaded CSV has no data rows.")

    if set(FEATURE_COLS).issubset(df.columns):
        rows = _score_rows(df[FEATURE_COLS].astype(float), high)
        return _summary(rows, high, "processed")

    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                "The CSV is missing required columns: " + ", ".join(missing)
                + ". Expected the Bank Marketing format (" + ", ".join(RAW_COLUMNS) + ")."
            ),
        )
    X = _features_from_raw(df)
    rows = _score_rows(X, high, extra=df)
    return _summary(rows, high, "raw")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8010"))
    print()
    print(f"  Open:  http://127.0.0.1:{port}/")
    print(f"  Ctrl+C to stop.")
    print()
    uvicorn.run("app:app", host=host, port=port, reload=True)
