"""
EvalAI - Phase 2: GenAI Feedback Engine
Generates comprehensive, pedagogical feedback for students:
  1. Correct concepts identified
  2. Conceptual errors & misconceptions
  3. Missing key technical concepts
  4. Step-by-step suggestions for improvement
  5. Ideal model answer generation
  6. Personalized motivational feedback
Supports:
  - Gemini API (if GEMINI_API_KEY is configured in env)
  - Rich Pedagogical Deterministic Engine (Offline / Always available fallback)
"""

import os
from typing import Dict, Any, Optional


def generate_genai_feedback(
    student_answer: str,
    reference_answer: str,
    question: str = "",
    rubric_result: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Produces a 6-part GenAI feedback report.
    """
    s_clean = str(student_answer).strip()
    r_clean = str(reference_answer).strip()
    q_clean = str(question).strip()
    
    if rubric_result is None:
        rubric_result = {}
        
    matched = rubric_result.get("matched_concepts", [])
    missing = rubric_result.get("missing_concepts", [])
    errors = rubric_result.get("errors_detected", [])
    total_marks = rubric_result.get("total_marks", 0.0)
    max_marks = rubric_result.get("max_marks", 10.0)
    norm_score = rubric_result.get("normalized_score", 0.0)
    
    # 1. Check if Gemini API is available via environment
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            return call_gemini_api(api_key, q_clean, r_clean, s_clean, rubric_result)
        except Exception:
            # Fall back to pedagogical engine
            pass
            
    # 2. Rich Pedagogical Feedback Engine (Always available, zero dependencies, instant)
    return generate_pedagogical_feedback(q_clean, r_clean, s_clean, matched, missing, errors, total_marks, max_marks, norm_score)


def generate_pedagogical_feedback(
    question: str,
    ref_answer: str,
    student_answer: str,
    matched: list,
    missing: list,
    errors: list,
    total_marks: float,
    max_marks: float,
    norm_score: float
) -> Dict[str, Any]:
    """Offline high-quality structured feedback generator."""
    
    # Section 1: Correct Concepts
    if matched:
        correct_concepts_text = (
            f"You correctly identified and applied key concepts: {', '.join(f'`{c}`' for c in matched)}. "
            "These accurately align with the required curriculum standards."
        )
    else:
        correct_concepts_text = "No core required technical concepts were correctly identified in your response."
        
    # Section 2: Errors & Misconceptions
    if errors:
        incorrect_statements_text = "\n".join([f"- ⚠️ {err}" for err in errors])
    elif norm_score == 0.0 and student_answer:
        incorrect_statements_text = "- ⚠️ The response does not answer the underlying question or uses unrelated statements."
    else:
        incorrect_statements_text = "No direct factual contradictions were identified in your writing."
        
    # Section 3: Missing Concepts
    if missing:
        missing_concepts_text = (
            f"To achieve full marks, your answer must incorporate these essential concepts: "
            f"{', '.join(f'`{m}`' for m in missing)}."
        )
    else:
        missing_concepts_text = "Great job! All primary target concepts from the marking scheme were present."
        
    # Section 4: Suggested Improvements
    improvements = []
    if errors:
        improvements.append("Clarify the foundational definition (e.g. avoid confusing opposite algorithmic or physical categories).")
    if missing:
        improvements.append(f"Explicitly define and connect the missing term(s): {', '.join(missing[:3])}.")
    if len(student_answer.split()) < len(ref_answer.split()) * 0.5:
        improvements.append("Elaborate further by explaining *why* and *how* the mechanism operates rather than just stating a brief summary.")
    if not improvements:
        improvements.append("Maintain this high level of conceptual clarity and precision in future exams.")
        
    suggested_improvements_text = "\n".join([f"{i+1}. {imp}" for i, imp in enumerate(improvements)])
    
    # Section 5: Ideal Model Answer
    ideal_answer_text = ref_answer
    
    # Section 6: Motivational Summary
    if norm_score >= 0.85:
        summary_text = f"🌟 Outstanding work! You scored {total_marks}/{max_marks} ({round(norm_score*100, 1)}%). Your understanding is comprehensive and rigorous."
    elif norm_score >= 0.50:
        summary_text = f"💡 Solid attempt ({total_marks}/{max_marks}). You demonstrated understanding of the baseline idea, but addressing the missing concepts above will take your score to the top band."
    else:
        summary_text = f"📚 Learning Opportunity ({total_marks}/{max_marks}). Your submission shows significant gaps or misconceptions. Review the Ideal Answer below and focus on the listed core concepts."
        
    return {
        "engine": "EvalAI Pedagogical Feedback Engine",
        "correct_concepts": correct_concepts_text,
        "incorrect_statements": incorrect_statements_text,
        "missing_concepts": missing_concepts_text,
        "suggested_improvements": suggested_improvements_text,
        "ideal_answer": ideal_answer_text,
        "personalized_summary": summary_text
    }


def call_gemini_api(api_key: str, question: str, ref_answer: str, student_answer: str, rubric_result: dict) -> Dict[str, Any]:
    """Optional online call to Gemini API for creative synthesis if key provided."""
    import json
    import urllib.request
    
    prompt = f"""You are an expert exam grader. Generate structured, pedagogical feedback for a student.
Question: {question}
Model Answer: {ref_answer}
Student Answer: {student_answer}
Rubric Marks: {rubric_result.get('total_marks')}/{rubric_result.get('max_marks')}

Return valid JSON with these exact keys:
"correct_concepts": (string),
"incorrect_statements": (string),
"missing_concepts": (string),
"suggested_improvements": (string),
"ideal_answer": (string),
"personalized_summary": (string)
"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    data = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as response:
        res = json.loads(response.read().decode("utf-8"))
        raw_text = res["candidates"][0]["content"]["parts"][0]["text"]
        # Extract JSON
        clean_json = raw_text[raw_text.find("{"):raw_text.rfind("}")+1]
        feedback_dict = json.loads(clean_json)
        feedback_dict["engine"] = "Gemini 1.5 Flash (Online)"
        return feedback_dict


if __name__ == "__main__":
    q = "What is Linear Regression and how does it predict outcomes?"
    ref = "Linear regression is a supervised learning algorithm that models relationship between variables using a best-fit line to predict continuous outcomes by minimizing mean squared error."
    student = "Linear regression is an unsupervised classification algorithm using decision trees to group data."
    
    mock_rubric = {
        "total_marks": 0.0,
        "max_marks": 10.0,
        "normalized_score": 0.0,
        "matched_concepts": [],
        "missing_concepts": ["supervised learning algorithm", "predict continuous outcomes", "mean squared error", "best fit line"],
        "errors_detected": [
            "Student claimed 'unsupervised', but reference specifies 'supervised'.",
            "Student claimed 'classification', but reference specifies 'regression'."
        ]
    }
    
    fb = generate_genai_feedback(student, ref, q, mock_rubric)
    print("=== GENAI FEEDBACK REPORT ===")
    print("Engine:", fb["engine"])
    print("\n1. Correct Concepts:\n", fb["correct_concepts"])
    print("\n2. Incorrect Statements:\n", fb["incorrect_statements"])
    print("\n3. Missing Concepts:\n", fb["missing_concepts"])
    print("\n4. Improvements:\n", fb["suggested_improvements"])
    print("\n5. Ideal Answer:\n", fb["ideal_answer"])
    print("\n6. Summary:\n", fb["personalized_summary"])
