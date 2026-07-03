import pandas as pd
import numpy as np
import joblib
from datetime import datetime, time
from pathlib import Path

# =========================
# 1. Load Model & Scaler
# =========================
model = joblib.load("models/XGBoost.pkl")  # or your best model
scaler = joblib.load("models/scaler.pkl")


# =========================
# 2. Convert Probability → Score → Bucket
# =========================
def assign_priority(prob):

    score = int(prob * 100)

    if score >= 80:
        bucket = "High"
    elif score >= 50:
        bucket = "Medium"
    else:
        bucket = "Low"

    return score, bucket


