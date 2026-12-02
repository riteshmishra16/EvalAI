import json
from pathlib import Path

nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
nb_dir.mkdir(parents=True, exist_ok=True)

eval_cells = [
    ("markdown", "# EvalAI - Step 6: Model Evaluation & Error Analysis\nComputing MAE, MSE, RMSE, R2, QWK, plotting Actual vs Predicted scores, and inspecting the top 20 error cases."),
    ("code", "import sys\nfrom pathlib import Path\nproject_root = Path('..').resolve()\nif str(project_root) not in sys.path:\n    sys.path.insert(0, str(project_root))\n\nimport joblib\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, cohen_kappa_score\n\nfrom src.features import extract_features\nsns.set_theme(style='whitegrid')"),
    ("code", "# 1. Load Test Data & Model\ntest_df = pd.read_parquet('../dataset/processed/test_clean.parquet')\nmodel = joblib.load('../models/baseline_model.pkl')\nvectorizer = joblib.load('../models/tfidf_vectorizer.pkl')\n\n# Extract features & predict\nX_test, _ = extract_features(test_df, vectorizer=vectorizer, is_train=False)\ny_test = test_df['normalized_grade']\ny_pred = np.clip(model.predict(X_test), 0.0, 1.0)\nprint('Predictions generated for', len(y_test), 'test samples.')"),
    ("code", "# 2. Calculate Evaluation Metrics\nmae = mean_absolute_error(y_test, y_pred)\nmse = mean_squared_error(y_test, y_pred)\nrmse = np.sqrt(mse)\nr2 = r2_score(y_test, y_pred)\n\n# Quadratic Weighted Kappa (QWK)\ny_true_bins = np.round(y_test * 4).astype(int)\ny_pred_bins = np.round(y_pred * 4).astype(int)\nqwk = cohen_kappa_score(y_true_bins, y_pred_bins, weights='quadratic')\n\nmetrics_df = pd.DataFrame([{\n    'MAE': round(mae, 4),\n    'MSE': round(mse, 4),\n    'RMSE': round(rmse, 4),\n    'R2 Score': round(r2, 4),\n    'QWK': round(qwk, 4)\n}])\nprint('=== MODEL EVALUATION METRICS ===')\ndisplay(metrics_df)"),
    ("code", "# 3. Actual vs Predicted Visualization\nplt.figure(figsize=(8, 6))\nplt.scatter(y_test, y_pred, alpha=0.35, color='royalblue')\nplt.plot([0, 1], [0, 1], color='red', linestyle='--', linewidth=2, label='Perfect Agreement (y = x)')\nplt.xlabel('Actual Human Score (0.0 - 1.0)', fontsize=12)\nplt.ylabel('Predicted AI Score (0.0 - 1.0)', fontsize=12)\nplt.title(f'Actual vs Predicted Scores (Test Set)\\nMAE: {mae:.3f} | QWK: {qwk:.3f}', fontsize=13)\nplt.legend()\nplt.tight_layout()\nplt.show()"),
    ("code", "# 4. Error Analysis - Top 20 Worst Predictions\nresults = pd.DataFrame({\n    'Question': test_df['question'],\n    'Student Answer': test_df['provided_answer'],\n    'Reference Answer': test_df['reference_answer'],\n    'Actual Score': y_test,\n    'Predicted Score': np.round(y_pred, 3)\n})\nresults['Error'] = results['Actual Score'] - results['Predicted Score']\nresults['Absolute_Error'] = results['Error'].abs()\n\ntop_20_errors = results.sort_values('Absolute_Error', ascending=False).head(20)\nprint('=== TOP 20 WORST PREDICTIONS (ERROR ANALYSIS) ===')\ndisplay(top_20_errors)")
]

nb = {
    "cells": [
        {
            "cell_type": c_type,
            "metadata": {},
            "source": [line + "\n" for line in content.splitlines()],
            "execution_count": None,
            "outputs": []
        }
        if c_type == "code" else
        {
            "cell_type": c_type,
            "metadata": {},
            "source": [line + "\n" for line in content.splitlines()]
        }
        for c_type, content in eval_cells
    ],
    "metadata": {
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(nb_dir / "06_Model_Evaluation.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Created 06_Model_Evaluation.ipynb")
