import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
import joblib
import os

# =========================
# 1. Train Models
# =========================
def train_models(X_train, y_train):

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    }

    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models


# =========================
# 2. Evaluate Models
# =========================
def evaluate_models(models, X_test, y_test):

    results = []

    for name, model in models.items():

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_prob)

        print(f"\n{name} Results:")
        print(classification_report(y_test, y_pred))

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "ROC-AUC": roc
        })

    return pd.DataFrame(results)


# =========================
# 3. Save Best Model
# =========================
def save_best_model(models, results_df):

    best_model_name = results_df.sort_values(by="ROC-AUC", ascending=False).iloc[0]["Model"]
    best_model = models[best_model_name]

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, f"models/{best_model_name}.pkl")

    print(f"\nBest Model: {best_model_name} saved successfully!")

    return best_model, best_model_name


# =========================
# 4. Probability-Based Scoring
# =========================
def predict_with_score(model, X_sample):

    prob = model.predict_proba(X_sample)[:, 1]

    # Convert probability into priority score (0–100)
    score = (prob * 100).astype(int)

    result = ["YES" if p > 0.5 else "NO" for p in prob]

    return result, prob, score


# =========================
# 5. Main Function
# =========================
def run_training_pipeline(X_train, X_test, y_train, y_test):

    # Train
    models = train_models(X_train, y_train)

    # Evaluate
    results_df = evaluate_models(models, X_test, y_test)
    print("\nModel Comparison:\n", results_df)

    # Save best
    best_model, best_name = save_best_model(models, results_df)

    return best_model, results_df


# =========================
# Example Usage
# =========================
if __name__ == "__main__":

    # Load your preprocessed data
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
    y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

    best_model, results = run_training_pipeline(X_train, X_test, y_train, y_test)

    # Example prediction
    sample = X_test.iloc[:5]

    result, prob, score = predict_with_score(best_model, sample)

    print("\nSample Predictions:")
    for i in range(len(result)):
        print(f"Prediction: {result[i]}, Probability: {prob[i]:.2f}, Score: {score[i]}")