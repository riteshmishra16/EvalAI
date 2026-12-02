import json
from pathlib import Path

nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
nb_dir.mkdir(parents=True, exist_ok=True)

rubric_cells = [
    ("markdown", "# EvalAI - Step 8: Rubric-Based Grading Architecture\nCombines XGBoost ML predictions with a 6-component rubric (Conceptual, Coverage, Factual, Relevance, Quality, Completeness)."),
    ("code", "import sys\nfrom pathlib import Path\nproject_root = Path('..').resolve()\nif str(project_root) not in sys.path:\n    sys.path.insert(0, str(project_root))\n\nimport pandas as pd\nfrom src.predict import evaluate_answer\nfrom src.rubric import evaluate_rubric"),
    ("code", "# Test Cases: Full marks vs Missing concept vs Factual error\nq = 'What causes the plain water drop on a flat surface to look like a dome?'\nref = 'Surface tension causes the plain water to look like a bead or dome.'\n\nstudent_good = 'The plain water looks like a dome because surface tension pulls the water molecules together.'\nstudent_missing = 'The plain water looks like a dome because water turns into a dome on flat surface.'\nstudent_contradict = 'Surface tension does not cause the water to look like a dome.'"),
    ("code", "# Case 1: Excellent Answer\nrep1 = evaluate_answer(student_good, ref, question=q, max_score=10.0)\nprint('=== CASE 1: FULL MARKS ===')\nprint(f'Total Marks: {rep1[\"total_marks\"]} / 10.0')\nprint('Components:', rep1['components'])\nprint('Missing:', rep1['missing_concepts'])\nprint('Feedback:', rep1['feedback'])"),
    ("code", "# Case 2: Missing Key Concept\nrep2 = evaluate_answer(student_missing, ref, question=q, max_score=10.0)\nprint('\\n=== CASE 2: MISSING CONCEPT ===')\nprint(f'Total Marks: {rep2[\"total_marks\"]} / 10.0')\nprint('Missing Concepts:', rep2['missing_concepts'])\nprint('Feedback:', rep2['feedback'])"),
    ("code", "# Case 3: Contradiction / Negation Error\nrep3 = evaluate_answer(student_contradict, ref, question=q, max_score=10.0)\nprint('\\n=== CASE 3: FACTUAL CONTRADICTION ===')\nprint(f'Total Marks: {rep3[\"total_marks\"]} / 10.0')\nprint('Errors Detected:', rep3['errors_detected'])\nprint('Feedback:', rep3['feedback'])")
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
        for c_type, content in rubric_cells
    ],
    "metadata": {
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(nb_dir / "08_Rubric_Grading_Pipeline.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Created 08_Rubric_Grading_Pipeline.ipynb")
