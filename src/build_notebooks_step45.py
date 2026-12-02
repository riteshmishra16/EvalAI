import json
from pathlib import Path

nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
nb_dir.mkdir(parents=True, exist_ok=True)

def create_notebook(cells, filepath):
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
            for c_type, content in cells
        ],
        "metadata": {
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Created {filepath.name}")

# 04_Feature_Engineering.ipynb
fe_cells = [
    ("markdown", "# EvalAI - Step 4: Simple & Interpretable Feature Engineering\nExtracting answer lengths, word overlap (Jaccard), and TF-IDF similarity."),
    ("code", "import sys\nfrom pathlib import Path\nproject_root = Path('..').resolve()\nif str(project_root) not in sys.path:\n    sys.path.insert(0, str(project_root))\n\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom src.features import extract_features\n\nsns.set_theme(style='whitegrid')"),
    ("code", "# 1. Load cleaned data\ntrain_df = pd.read_parquet('../dataset/processed/train_clean.parquet')\nval_df = pd.read_parquet('../dataset/processed/validation_clean.parquet')\nprint('Train rows:', len(train_df), '| Validation rows:', len(val_df))"),
    ("code", "# 2. Extract features\nX_train, vectorizer = extract_features(train_df, is_train=True)\nX_val, _ = extract_features(val_df, vectorizer=vectorizer, is_train=False)\n\nprint('Extracted Features:')\ndisplay(X_train.head(5))"),
    ("code", "# 3. Correlation with Target (normalized_grade)\ncorr_df = X_train.copy()\ncorr_df['target_score'] = train_df['normalized_grade']\n\ncorrelations = corr_df.corr()['target_score'].drop('target_score').sort_values(ascending=False)\nprint('Feature Correlation with Target Score:')\ndisplay(correlations)\n\nplt.figure(figsize=(9, 4))\ncorrelations.plot(kind='bar', color='royalblue')\nplt.title('Correlation of Features with Student Score')\nplt.xlabel('Features')\nplt.ylabel('Pearson Correlation')\nplt.tight_layout()\nplt.show()")
]
create_notebook(fe_cells, nb_dir / "04_Feature_Engineering.ipynb")

# 05_Model_Training.ipynb
mt_cells = [
    ("markdown", "# EvalAI - Step 5: Baseline ML Model Development & Evaluation\nComparing Linear (Ridge) vs Non-Linear (Random Forest) models using MAE, RMSE, R2, and QWK."),
    ("code", "import sys\nfrom pathlib import Path\nproject_root = Path('..').resolve()\nif str(project_root) not in sys.path:\n    sys.path.insert(0, str(project_root))\n\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\nfrom src.models import train_and_evaluate\n\nresults_df = train_and_evaluate()\ndisplay(results_df)"),
    ("code", "# Visualize Comparison\nplt.figure(figsize=(8, 4))\nresults_melted = results_df.melt(id_vars=['Model'], value_vars=['MAE', 'RMSE', 'QWK'], var_name='Metric', value_name='Score')\nsns.barplot(data=results_melted, x='Metric', y='Score', hue='Model', palette='Set2')\nplt.title('Model Performance Comparison')\nplt.ylim(0, 0.6)\nplt.tight_layout()\nplt.show()")
]
create_notebook(mt_cells, nb_dir / "05_Model_Training.ipynb")
print("04 & 05 notebooks generated successfully!")
