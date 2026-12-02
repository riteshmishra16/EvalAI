"""
EvalAI - Phase 1: Comprehensive Model Evaluation, Residual Analysis & Cross-Validation
Computes:
  - MAE, MSE, RMSE, R2 Score, QWK (Quadratic Weighted Kappa)
  - 5-Fold Cross-Validation on training data
  - Residual Analysis (Residuals vs Predicted & Error Distribution)
  - Full Model Comparison Table
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, cohen_kappa_score
from sklearn.model_selection import KFold, cross_val_score
import xgboost as xgb

from src.features import extract_features

sns.set_theme(style="whitegrid")


def run_comprehensive_evaluation():
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 65)
    print(" EvalAI - PHASE 1: COMPREHENSIVE MODEL EVALUATION")
    print("=" * 65)
    
    # 1. Load Data
    train_df = pd.read_parquet(processed_dir / "train_clean.parquet")
    test_df = pd.read_parquet(processed_dir / "test_clean.parquet")
    vectorizer = joblib.load(models_dir / "tfidf_vectorizer.pkl")
    
    print(f"Loaded Train: {len(train_df)} records | Test: {len(test_df)} records")
    
    # 2. Extract Features
    X_train, _ = extract_features(train_df, vectorizer=vectorizer, is_train=False)
    y_train = train_df["normalized_grade"]
    
    X_test, _ = extract_features(test_df, vectorizer=vectorizer, is_train=False)
    y_test = test_df["normalized_grade"]
    
    # 3. Define Models for Comparison
    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        "XGBoost Regressor": xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.07, random_state=42)
    }
    
    comparison_records = []
    trained_models = {}
    test_predictions = {}
    
    for name, model in models.items():
        print(f"\nTraining & Evaluating: {name} ...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        preds = np.clip(model.predict(X_test), 0.0, 1.0)
        test_predictions[name] = preds
        
        # Basic Metrics
        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, preds)
        
        # Quadratic Weighted Kappa (QWK)
        y_true_bins = np.round(y_test * 4).astype(int)
        y_pred_bins = np.round(preds * 4).astype(int)
        qwk = cohen_kappa_score(y_true_bins, y_pred_bins, weights="quadratic")
        
        # 5-Fold Cross Validation on Train Data
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2", n_jobs=-1)
        cv_r2_mean = cv_scores.mean()
        cv_r2_std = cv_scores.std()
        
        comparison_records.append({
            "Model": name,
            "MAE": round(mae, 4),
            "MSE": round(mse, 4),
            "RMSE": round(rmse, 4),
            "R2 Score": round(r2, 4),
            "QWK (Kappa)": round(qwk, 4),
            "5-Fold CV R2": f"{cv_r2_mean:.4f} (+/- {cv_r2_std:.4f})"
        })
        
    comp_df = pd.DataFrame(comparison_records)
    print("\n" + "=" * 65)
    print(" MODEL BENCHMARK COMPARISON TABLE")
    print("=" * 65)
    print(comp_df.to_string(index=False))
    
    comp_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    print(f"\nSaved comparison table to: {reports_dir / 'model_comparison.csv'}")
    
    # 4. Residual Analysis for Best Model (XGBoost)
    xgb_preds = test_predictions["XGBoost Regressor"]
    residuals = y_test - xgb_preds
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Subplot 1: Residual Distribution (Histogram + KDE)
    sns.histplot(residuals, bins=35, kde=True, ax=axes[0], color="teal")
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Residual Distribution (Mean: {residuals.mean():.4f})", fontsize=12)
    axes[0].set_xlabel("Residual (Actual - Predicted)")
    axes[0].set_ylabel("Count")
    
    # Subplot 2: Residuals vs Predicted (Homoscedasticity Check)
    axes[1].scatter(xgb_preds, residuals, alpha=0.35, color="royalblue", edgecolors="none")
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_title("Residuals vs Predicted Marks (Bias Check)", fontsize=12)
    axes[1].set_xlabel("Predicted Marks (0.0 to 1.0)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    
    # Subplot 3: Mean Error across Score Buckets
    test_buckets = pd.DataFrame({
        "Actual": y_test,
        "Predicted": xgb_preds,
        "Abs_Error": np.abs(residuals)
    })
    test_buckets["Score_Tier"] = pd.cut(
        test_buckets["Actual"],
        bins=[-0.01, 0.25, 0.50, 0.75, 1.01],
        labels=["0-25% (F)", "25-50% (D/C)", "50-75% (B)", "75-100% (A)"]
    )
    bucket_mae = test_buckets.groupby("Score_Tier", observed=False)["Abs_Error"].mean().reset_index()
    
    sns.barplot(data=bucket_mae, x="Score_Tier", y="Abs_Error", ax=axes[2], palette="Blues_d")
    axes[2].set_title("Mean Absolute Error across Grade Tiers", fontsize=12)
    axes[2].set_xlabel("Student Grade Tier")
    axes[2].set_ylabel("Mean Absolute Error")
    
    plt.tight_layout()
    residual_plot_path = reports_dir / "residual_analysis.png"
    plt.savefig(residual_plot_path, dpi=200)
    plt.close()
    print(f"Saved Residual Analysis Plots to: {residual_plot_path}")
    
    return comp_df


if __name__ == "__main__":
    run_comprehensive_evaluation()
