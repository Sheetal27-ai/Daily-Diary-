# Intelligent Call Prioritization System (ICPS)

A machine-learning system that ranks customers by their likelihood of responding
positively to a call, so that call-centre agents contact the most promising
customers first.

## Project structure

| Path | Purpose |
|------|---------|
| `data/data.csv` | UCI Bank Marketing dataset (`;`-separated) |
| `datapreprocessing` | Cleaning, feature engineering, encoding, scaling and SMOTE |
| `data/processed/` | Train/test splits produced by preprocessing |
| `model_train.py` | Trains Logistic Regression, Random Forest and XGBoost; saves the best model |
| `models/` | Saved `XGBoost.pkl` and `scaler.pkl` |
| `priority_ranking_system.py` | Priority scores, High/Medium/Low buckets, business rules and ranking |
| `app.py` | FastAPI backend |
| `main.py` | Entry point (`uvicorn main:app`) |
| `appp.html` | Web dashboard |
| `run_server.bat` | Starts the server on Windows |

## Setup

```
pip install -r requirments.txt
```

## Running the pipeline

```
python datapreprocessing
python model_train.py
python priority_ranking_system.py
```

## Running the web app

```
python -m uvicorn app:app --host 0.0.0.0 --port 8010
```

or double-click `run_server.bat`, then open http://127.0.0.1:8010/.

## Testing

- `GET /health` should return `{"ok": true}`.
- `GET /metrics` should report `modelLoaded: true` and the High/Medium/Low counts.
- `GET /call-list` should return the top 20 customers sorted by priority score.

## API reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Serves the dashboard (`appp.html`) |
| GET | `/health` | Health check |
| POST | `/score` | Priority score (0–100) for an incoming call |
| POST | `/predict` | Score and priority bucket for an incoming call |
| POST | `/resolve-call` | Suggested actions and a resolution-log template |
| GET | `/metrics` | Count of test customers in each priority bucket |
| GET | `/call-list` | Top 20 customers to call |

## Priority buckets

| Score | Bucket |
|-------|--------|
| 80–100 | High |
| 50–79 | Medium |
| 0–49 | Low |
