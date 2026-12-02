import json
from pathlib import Path

nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
nb_dir.mkdir(parents=True, exist_ok=True)

comp_cells = [
    ("markdown", "# EvalAI - Phase 1: Comprehensive Model Evaluation & Error Analysis\nBenchmark comparison of Ridge vs Random Forest vs XGBoost, 5-Fold Cross Validation, and Residual Analysis."),
    ("code", "import sys\nfrom pathlib import Path\nproject_root = Path('..').resolve()\nif str(project_root) not in sys.path:\n    sys.path.insert(0, str(project_root))\n\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom src.comprehensive_evaluation import run_comprehensive_evaluation"),
    ("code", "# 1. Run Complete Benchmark Evaluation\ncomp_df = run_comprehensive_evaluation()\ndisplay(comp_df)"),
    ("code", "# 2. Visualize Benchmark Metrics\nmetrics = ['MAE', 'RMSE', 'R2 Score', 'QWK (Kappa)']\nfig, axes = plt.subplots(1, 4, figsize=(20, 4))\nfor i, metric in enumerate(metrics):\n    comp_df.plot.bar(x='Model', y=metric, ax=axes[i], color=['#4e79a7', '#f28e2b', '#59a14f'], legend=False)\n    axes[i].set_title(metric, fontsize=13)\n    axes[i].set_ylabel('Score')\n    axes[i].set_xlabel('')\n    axes[i].tick_params(axis='x', rotation=20)\nplt.tight_layout()\nplt.show()"),
    ("code", "# 3. View Saved Residual Plots\nfrom IPython.display import Image\nImage(filename='../reports/residual_analysis.png')")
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
        for c_type, content in comp_cells
    ],
    "metadata": {
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(nb_dir / "09_Comprehensive_Evaluation.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Created 09_Comprehensive_Evaluation.ipynb")
