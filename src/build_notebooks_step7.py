import json
from pathlib import Path

nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
nb_dir.mkdir(parents=True, exist_ok=True)

xgb_cells = [
    ("markdown", "# EvalAI - Step 7: Model Improvement (XGBoost) & Feature Explainability\nTraining Gradient Boosted Trees to improve QWK score, and analyzing feature importances."),
    ("code", "import sys\nfrom pathlib import Path\nproject_root = Path('..').resolve()\nif str(project_root) not in sys.path:\n    sys.path.insert(0, str(project_root))\n\nimport joblib\nimport pandas as pd\nimport numpy as np\nimport xgboost as xgb\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, cohen_kappa_score\n\nfrom src.features import extract_features\nsns.set_theme(style='whitegrid')"),
    ("code", "# 1. Load Data\ntrain_df = pd.read_parquet('../dataset/processed/train_clean.parquet')\ntest_df = pd.read_parquet('../dataset/processed/test_clean.parquet')\nvectorizer = joblib.load('../models/tfidf_vectorizer.pkl')\n\nX_train, _ = extract_features(train_df, vectorizer=vectorizer, is_train=False)\ny_train = train_df['normalized_grade']\n\nX_test, _ = extract_features(test_df, vectorizer=vectorizer, is_train=False)\ny_test = test_df['normalized_grade']\nprint(f'Train samples: {len(X_train)} | Test samples: {len(X_test)}')"),
    ("code", "# 2. Train XGBoost Model\nxgb_model = xgb.XGBRegressor(\n    n_estimators=120,\n    max_depth=5,\n    learning_rate=0.07,\n    random_state=42\n)\nxgb_model.fit(X_train, y_train)\n\ny_pred = np.clip(xgb_model.predict(X_test), 0.0, 1.0)\n\nmae = mean_absolute_error(y_test, y_pred)\nmse = mean_squared_error(y_test, y_pred)\nrmse = np.sqrt(mse)\nr2 = r2_score(y_test, y_pred)\n\ny_true_bins = np.round(y_test * 4).astype(int)\ny_pred_bins = np.round(y_pred * 4).astype(int)\nqwk = cohen_kappa_score(y_true_bins, y_pred_bins, weights='quadratic')\n\nprint('=== XGBOOST PERFORMANCE ON UNSEEN TEST SET ===')\nprint(f'MAE:      {mae:.4f}')\nprint(f'RMSE:     {rmse:.4f}')\nprint(f'R2 Score: {r2:.4f}')\nprint(f'QWK:      {qwk:.4f}')"),
    ("code", "# 3. Feature Explainability (Feature Importance)\nimportances = pd.Series(xgb_model.feature_importances_, index=X_train.columns).sort_values(ascending=True)\n\nplt.figure(figsize=(10, 5))\nimportances.plot(kind='barh', color='teal')\nplt.title('XGBoost Feature Importance (Which features drive grading?)')\nplt.xlabel('Importance Weight')\nplt.tight_layout()\nplt.show()\n\ndisplay(importances.sort_values(ascending=False).to_frame(name='Importance'))")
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
        for c_type, content in xgb_cells
    ],
    "metadata": {
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(nb_dir / "07_Model_Improvement_XGBoost.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Created 07_Model_Improvement_XGBoost.ipynb")
