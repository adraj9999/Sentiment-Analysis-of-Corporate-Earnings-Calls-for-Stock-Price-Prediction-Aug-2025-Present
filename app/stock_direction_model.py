# train_finance_model.py
from __future__ import annotations

import os
import argparse
from datetime import datetime
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import joblib

warnings.filterwarnings("ignore")

DEFAULT_SPLIT_DATE = "2024-01-01"  # train before this date, test on/after

META_COLS = {"ticker","date","adj_close"}
LABEL_COLS = {"y_class","y_reg"}

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    # Remove non-finite
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df

def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in META_COLS | LABEL_COLS]

def time_split(df: pd.DataFrame, split_date: str):
    split_dt = pd.to_datetime(split_date)
    train_df = df[df["date"] < split_dt].sort_values("date").copy()
    test_df = df[df["date"] >= split_dt].sort_values("date").copy()
    return train_df, test_df

def train_and_eval(df: pd.DataFrame, split_date: str, out_dir: str):
    feats = feature_columns(df)
    train_df, test_df = time_split(df, split_date)

    X_train, y_train = train_df[feats].values, train_df["y_class"].astype(int).values
    X_test, y_test = test_df[feats].values, test_df["y_class"].astype(int).values

    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError("Need both classes in train and test for classification.")

    # 1) Logistic Regression
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))
    ])
    logreg.fit(X_train, y_train)
    lr_pred = logreg.predict(X_test)
    lr_proba = logreg.predict_proba(X_test)[:, 1]
    lr_metrics = {
        "model": "LogisticRegression",
        "accuracy": float(accuracy_score(y_test, lr_pred)),
        "f1": float(f1_score(y_test, lr_pred)),
        "roc_auc": float(roc_auc_score(y_test, lr_proba)),
        "confusion_matrix": confusion_matrix(y_test, lr_pred).tolist(),
        "report": classification_report(y_test, lr_pred, digits=3)
    }

    # 2) Random Forest
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_metrics = {
        "model": "RandomForest",
        "accuracy": float(accuracy_score(y_test, rf_pred)),
        "f1": float(f1_score(y_test, rf_pred)),
        "roc_auc": float(roc_auc_score(y_test, rf_proba)),
        "confusion_matrix": confusion_matrix(y_test, rf_pred).tolist(),
        "report": classification_report(y_test, rf_pred, digits=3),
        "feature_importances": {f: float(im) for f, im in sorted(zip(feats, rf.feature_importances_), key=lambda x: x[1], reverse=True)[:25]}
    }

    # Save artifacts
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump({"model": logreg, "features": feats, "split_date": split_date}, os.path.join(out_dir, "logreg_finance.joblib"))
    joblib.dump({"model": rf, "features": feats, "split_date": split_date}, os.path.join(out_dir, "rf_finance.joblib"))

    # Save predictions
    pred_df = test_df[["ticker","date","adj_close","y_class"]].copy()
    pred_df["lr_prob_up"] = lr_proba
    pred_df["lr_pred"] = lr_pred
    pred_df["rf_prob_up"] = rf_proba
    pred_df["rf_pred"] = rf_pred
    pred_df.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)

    # Save metrics
    metrics = {"logreg": lr_metrics, "random_forest": rf_metrics}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("LogReg:", {k: v for k, v in lr_metrics.items() if k not in ["report","confusion_matrix"]})
    print(lr_metrics["report"])
    print("RandomForest:", {k: v for k, v in rf_metrics.items() if k not in ["report","confusion_matrix","feature_importances"]})
    print(rf_metrics["report"])
    print("Top RF importances (first 10):")
    top10 = list(rf_metrics["feature_importances"].items())[:10]
    for k, v in top10:
        print(f"  {k}: {v:.4f}")

def _cli():
    parser = argparse.ArgumentParser(description="Train finance-only direction models.")
    parser.add_argument("--data", default="data/finance_dataset.csv", help="Path to dataset CSV")
    parser.add_argument("--split-date", default=DEFAULT_SPLIT_DATE, help="Train before this date; test on/after")
    parser.add_argument("--out-dir", default="models_finance", help="Where to save models/metrics")
    args = parser.parse_args()

    df = load_dataset(args.data)
    train_and_eval(df, args.split_date, args.out_dir)

if __name__ == "__main__":
    _cli()