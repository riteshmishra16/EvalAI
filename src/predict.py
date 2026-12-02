"""
EvalAI - Complete Production Grading Pipeline
Combines:
  1. Multi-Word Concept Extraction
  2. Contradiction Detection Layer
  3. XGBoost Prediction & 30/25/20/10/10/5 Rubric
  4. Phase 2 GenAI Feedback Engine
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any
import joblib
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import extract_features
from src.rubric import evaluate_rubric
from src.genai_feedback import generate_genai_feedback

MODELS_DIR = PROJECT_ROOT / "models"
XGB_PATH = MODELS_DIR / "xgboost_model.pkl"
RF_PATH = MODELS_DIR / "baseline_model.pkl"
VEC_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"

_model = None
_vectorizer = None
_model_name = ""


def get_model_and_vectorizer():
    global _model, _vectorizer, _model_name
    if _model is None or _vectorizer is None:
        if not VEC_PATH.exists():
            raise FileNotFoundError("Vectorizer not found in models/. Run src/models.py first.")
            
        if XGB_PATH.exists():
            _model = joblib.load(XGB_PATH)
            _model_name = "XGBoost + Contradiction Gated Rubric"
        elif RF_PATH.exists():
            _model = joblib.load(RF_PATH)
            _model_name = "Random Forest + Contradiction Gated Rubric"
        else:
            raise FileNotFoundError("No trained model found in models/.")
            
        _vectorizer = joblib.load(VEC_PATH)
    return _model, _vectorizer, _model_name


def evaluate_answer(
    student_answer: str,
    reference_answer: str,
    question: Optional[str] = "",
    max_score: float = 100.0
) -> Dict[str, Any]:
    """
    Evaluates student answer through the complete 4-tier pipeline and generates GenAI feedback.
    """
    model, vectorizer, model_name = get_model_and_vectorizer()
    
    s_clean = str(student_answer).strip() if student_answer else ""
    r_clean = str(reference_answer).strip() if reference_answer else ""
    q_clean = str(question).strip() if question else ""
    
    # 1. Blank Answer Check
    if not s_clean:
        rubric_report = evaluate_rubric(s_clean, r_clean, q_clean, tfidf_sim=0.0, ml_score=0.0, max_score=max_score)
        genai_fb = generate_genai_feedback(s_clean, r_clean, q_clean, rubric_report)
        return {
            "question": q_clean,
            "student_answer": "",
            "reference_answer": r_clean,
            "model_used": model_name,
            **rubric_report,
            "genai_feedback": genai_fb,
            "features": {}
        }
        
    # 2. Extract NLP Features (TF-IDF, Jaccard, Length)
    df = pd.DataFrame([{
        "provided_answer": s_clean,
        "reference_answer": r_clean,
        "question": q_clean
    }])
    features, _ = extract_features(df, vectorizer=vectorizer, is_train=False)
    tfidf_sim = float(features["tfidf_similarity"].iloc[0])
    jaccard_sim = float(features["jaccard_similarity"].iloc[0])

    # 3. XGBoost ML Score
    raw_ml_pred = float(model.predict(features)[0])
    ml_norm_score = max(0.0, min(1.0, raw_ml_pred))

    # 4. Semantic Rubric Evaluation (concept matching is a bonus, not a gate)
    rubric_report = evaluate_rubric(
        student_answer=s_clean,
        reference_answer=r_clean,
        question=q_clean,
        tfidf_sim=tfidf_sim,
        ml_score=ml_norm_score,
        max_score=max_score,
        jaccard_sim=jaccard_sim,
    )
    
    # 5. Phase 2: GenAI Feedback Engine
    genai_fb = generate_genai_feedback(
        student_answer=s_clean,
        reference_answer=r_clean,
        question=q_clean,
        rubric_result=rubric_report
    )
    
    feat_dict = features.to_dict(orient="records")[0]
    for k, v in feat_dict.items():
        if isinstance(v, float):
            feat_dict[k] = round(v, 4)
            
    final_marks = rubric_report.get("total_marks", 0.0)
    norm_val = rubric_report.get("normalized_score", 0.0)
    
    return {
        "question": q_clean,
        "student_answer": s_clean,
        "reference_answer": r_clean,
        "model_used": model_name,
        "ml_raw_score": round(ml_norm_score, 4),
        "total_marks": final_marks,
        "scaled_score": final_marks,
        "max_marks": max_score,
        "max_score": max_score,
        "normalized_score": norm_val,
        "components": rubric_report.get("components", {}),
        "raw_scores": rubric_report.get("raw_scores", {}),
        "matched_concepts": rubric_report.get("matched_concepts", []),
        "missing_concepts": rubric_report.get("missing_concepts", []),
        "errors_detected": rubric_report.get("errors_detected", []),
        "feedback": rubric_report.get("feedback", ""),
        "genai_feedback": genai_fb,
        "features": feat_dict
    }


if __name__ == "__main__":
    q = "What is Linear Regression and how does it predict outcomes?"
    ref = "Linear regression is a supervised learning algorithm that models relationship between variables using a best-fit line to predict continuous outcomes by minimizing mean squared error."
    student = "Linear regression is an unsupervised classification algorithm using decision trees to group data."
    
    res = evaluate_answer(student, ref, question=q, max_score=10.0)
    print("Final Marks:", res["total_marks"])
    print("GenAI Summary:", res["genai_feedback"]["personalized_summary"])
