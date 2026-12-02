"""
EvalAI - Step 1: Model Evaluation & Error Analysis
Usage:
  python src/evaluate.py
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, cohen_kappa_score

from src.features import extract_features

def run_evaluation():
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print(" EvalAI - MODEL EVALUATION (TEST SET)")
    print("=" * 60)
    
    # 1. Load Test Dataset & Trained Model
    test_df = pd.read_parquet(processed_dir / "test_clean.parquet")
    model = joblib.load(models_dir / "baseline_model.pkl")
    vectorizer = joblib.load(models_dir / "tfidf_vectorizer.pkl")
    print(f"Loaded {len(test_df)} test records successfully.")
    
    # 2. Extract Features & Predict
    X_test, _ = extract_features(test_df, vectorizer=vectorizer, is_train=False)
    y_test = test_df["normalized_grade"]
    y_pred = np.clip(model.predict(X_test), 0.0, 1.0)
    
    # 3. Step 1: Compute Metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    # QWK (5-class discrete scale)
    y_true_bins = np.round(y_test * 4).astype(int)
    y_pred_bins = np.round(y_pred * 4).astype(int)
    qwk = cohen_kappa_score(y_true_bins, y_pred_bins, weights="quadratic")
    
    print("\n--- Regression & Agreement Metrics ---")
    print(f"MAE (Mean Absolute Error):          {mae:.4f}")
    print(f"MSE (Mean Squared Error):           {mse:.4f}")
    print(f"RMSE (Root Mean Squared Error):     {rmse:.4f}")
    print(f"R2 Score (Variance Explained):      {r2:.4f}")
    print(f"QWK (Quadratic Weighted Kappa):     {qwk:.4f}")
    
    # 4. Step 2: Actual vs Predicted Visualization
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.35, color="royalblue", edgecolors="none")
    # Diagonal ideal line
    plt.plot([0, 1], [0, 1], color="red", linestyle="--", linewidth=2, label="Ideal Prediction (y = x)")
    plt.xlabel("Actual Human Marks (0.0 - 1.0)", fontsize=12)
    plt.ylabel("Predicted AI Marks (0.0 - 1.0)", fontsize=12)
    plt.title(f"EvalAI: Actual vs Predicted Scores (Test Set)\nMAE: {mae:.3f} | QWK: {qwk:.3f}", fontsize=13)
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    
    plot_path = reports_dir / "actual_vs_predicted.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"\nSaved plot to: {plot_path}")
    
    # 5. Step 3: Error Analysis
    results = pd.DataFrame({
        "question": test_df["question"],
        "provided_answer": test_df["provided_answer"],
        "reference_answer": test_df["reference_answer"],
        "Actual": y_test,
        "Predicted": np.round(y_pred, 3)
    })
    results["Error"] = results["Actual"] - results["Predicted"]
    results["Absolute_Error"] = results["Error"].abs()
    
    # Top 20 worst errors
    top20_errors = results.sort_values("Absolute_Error", ascending=False).head(20)
    csv_path = reports_dir / "error_analysis_top20.csv"
    top20_errors.to_csv(csv_path, index=False)
    print(f"Saved Top 20 Error Analysis to: {csv_path}")
    
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "QWK": round(qwk, 4),
        "top_errors": top20_errors
    }

if __name__ == "__main__":
    run_evaluation()
