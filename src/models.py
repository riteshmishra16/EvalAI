"""
EvalAI - Baseline ML Models & Evaluation Module
Author: EvalAI Team
Description:
  Trains Ridge & Random Forest baseline models and evaluates using
  MAE, RMSE, R2, and Quadratic Weighted Kappa (QWK).
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, cohen_kappa_score

from src.features import extract_features


def calculate_qwk(y_true, y_pred, num_bins: int = 5):
    """
    Computes Quadratic Weighted Kappa (QWK) by converting continuous
    scores (0.0 to 1.0) into discrete grading buckets (e.g., 0 to 4).
    """
    y_true_bins = np.round(np.clip(y_true, 0, 1) * (num_bins - 1)).astype(int)
    y_pred_bins = np.round(np.clip(y_pred, 0, 1) * (num_bins - 1)).astype(int)
    return cohen_kappa_score(y_true_bins, y_pred_bins, weights="quadratic")


def evaluate_predictions(y_true, y_pred):
    """Computes all essential evaluation metrics."""
    # Ensure predictions stay within valid range [0.0, 1.0]
    clipped_pred = np.clip(y_pred, 0.0, 1.0)
    
    mae = mean_absolute_error(y_true, clipped_pred)
    rmse = root_mean_squared_error(y_true, clipped_pred)
    r2 = r2_score(y_true, clipped_pred)
    qwk = calculate_qwk(y_true, clipped_pred)
    
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "QWK": round(qwk, 4)
    }


def train_and_evaluate():
    """Trains baseline models on train_clean and evaluates on validation_clean."""
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Clean Data
    print("Loading cleaned datasets...")
    train_df = pd.read_parquet(processed_dir / "train_clean.parquet")
    val_df = pd.read_parquet(processed_dir / "validation_clean.parquet")
    
    # 2. Extract Features
    print("Extracting features (Length, Jaccard, TF-IDF)...")
    X_train, vectorizer = extract_features(train_df, is_train=True)
    y_train = train_df["normalized_grade"]
    
    X_val, _ = extract_features(val_df, vectorizer=vectorizer, is_train=False)
    y_val = val_df["normalized_grade"]
    
    # 3. Model 1: Ridge Regression (Simple Linear Baseline)
    print("\n--- Training Model 1: Ridge Regression ---")
    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_train, y_train)
    ridge_preds = ridge_model.predict(X_val)
    ridge_metrics = evaluate_predictions(y_val, ridge_preds)
    print("Ridge Results:", ridge_metrics)
    
    # 4. Model 2: Random Forest Regressor (Non-linear Baseline)
    print("\n--- Training Model 2: Random Forest ---")
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_val)
    rf_metrics = evaluate_predictions(y_val, rf_preds)
    print("Random Forest Results:", rf_metrics)
    
    # 5. Save the best performing baseline model and vectorizer
    best_model = rf_model if rf_metrics["QWK"] >= ridge_metrics["QWK"] else ridge_model
    best_name = "Random Forest" if best_model == rf_model else "Ridge"
    
    joblib.dump(best_model, models_dir / "baseline_model.pkl")
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.pkl")
    print(f"\nSaved Best Model ({best_name}) and Vectorizer to {models_dir}")
    
    # Summary Table
    comparison_df = pd.DataFrame([
        {"Model": "Ridge Regression", **ridge_metrics},
        {"Model": "Random Forest", **rf_metrics}
    ])
    return comparison_df


if __name__ == "__main__":
    results = train_and_evaluate()
    print("\nModel Comparison:")
    print(results.to_string(index=False))
