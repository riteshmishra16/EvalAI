"""
EvalAI - Semantic Rubric Engine (v4.0)
--------------------------------------
Scoring Philosophy:
  - PRIMARY (70%): Semantic similarity signals — TF-IDF cosine + ML model prediction
    These capture MEANING, not exact words. A paraphrased correct answer still scores high.
  - BONUS (20%): Technical concept coverage — extra credit for hitting key terms
  - ACCURACY (10%): Factual accuracy — penalizes direct contradictions only

Zero Gate:
  - 0 marks ONLY if contradictions >= 2 (fundamentally wrong) OR answer is semantically
    unrelated (tfidf < 0.08 AND ml < 0.2 AND jaccard < 0.05)

This means:
  "Linear regression minimizes squared residuals to fit a line" -> HIGH score
  even if exact phrases like "mean squared error" or "best-fit line" aren't typed.
"""

import re
from typing import Dict, Any, List, Optional
from src.contradiction import detect_contradictions
from src.concept_extractor import extract_technical_concepts, match_concepts

CAUSAL_CONNECTIVES = {
    "because", "causes", "caused", "due", "therefore", "hence", "result",
    "results", "since", "leads", "makes", "minimizing", "optimizing",
    "thus", "consequently", "so that", "in order to", "which means"
}


def evaluate_rubric(
    student_answer: str,
    reference_answer: str,
    question: Optional[str] = "",
    tfidf_sim: float = 0.0,
    ml_score: float = 0.0,
    max_score: float = 100.0,
    jaccard_sim: float = 0.0,
) -> Dict[str, Any]:
    """
    Semantic-first rubric evaluation.
    TF-IDF + ML score are the primary signals. Concept matching is a bonus.
    """
    s_raw = str(student_answer).strip()
    r_raw = str(reference_answer).strip()
    q_raw = str(question).strip() if question else ""

    # ── 0. Blank Answer ──────────────────────────────────────────────────────
    if not s_raw:
        return build_zero_report(
            reason="Student answer is completely blank.",
            max_score=max_score,
            missing_concepts=extract_technical_concepts(r_raw)
        )

    # ── 1. Contradiction Detection ────────────────────────────────────────────
    contradictions, contradiction_factor = detect_contradictions(s_raw, r_raw)

    # ── 2. Concept Extraction (for display & bonus, NOT as gate) ─────────────
    ref_concepts = extract_technical_concepts(r_raw, question_prompt=q_raw)
    q_concepts = set(extract_technical_concepts(q_raw)) if q_raw else set()
    target_concepts = [c for c in ref_concepts if c not in q_concepts] or ref_concepts
    matched_concepts, missing_concepts = match_concepts(s_raw, target_concepts)

    # ── 3. Fatal Check: 2+ Contradictions = Score 0 ──────────────────────────
    if len(contradictions) >= 2:
        return build_zero_report(
            reason="Fundamental Factual Errors: Core definitions contradict the marking scheme.",
            max_score=max_score,
            missing_concepts=missing_concepts,
            contradictions=contradictions
        )

    # ── 4. Completely Off-Topic Check ─────────────────────────────────────────
    # Only score 0 if semantically unrelated (no TF-IDF, no ML signal, no word overlap)
    is_off_topic = (tfidf_sim < 0.08 and ml_score < 0.20 and jaccard_sim < 0.05)
    if is_off_topic and len(matched_concepts) == 0:
        return build_zero_report(
            reason="Answer appears completely unrelated to the question topic.",
            max_score=max_score,
            missing_concepts=missing_concepts,
            contradictions=contradictions
        )

    # ══════════════════════════════════════════════════════════════════════════
    # 5. SEMANTIC-FIRST SCORING
    # ══════════════════════════════════════════════════════════════════════════

    # ── A. Semantic Score (PRIMARY — 70% of total) ───────────────────────────
    # ML score = 65% (captures meaning even with different words)
    # TF-IDF  = 35% (surface lexical overlap boost)
    tfidf_capped = min(1.0, tfidf_sim * 1.2)
    semantic_score = (0.65 * min(1.0, ml_score)) + (0.35 * tfidf_capped)
    semantic_score = min(1.0, max(0.0, semantic_score))

    # Apply contradiction penalty to semantic score
    if len(contradictions) == 1:
        semantic_score *= 0.4   # heavy penalty for one clear factual error

    # ── B. Concept Coverage Bonus (20% of total) ─────────────────────────────
    # Extra credit for explicitly mentioning key terms — not punished for missing them
    coverage_ratio = len(matched_concepts) / max(1, len(target_concepts))
    concept_bonus = min(1.0, coverage_ratio)

    # ── C. Factual Accuracy (10% of total) ───────────────────────────────────
    accuracy_score = contradiction_factor  # 1.0 clean, 0.25 one error, 0.0 two+ errors

    # ── D. Explanation Quality micro-bonus ───────────────────────────────────
    s_tokens = set(re.findall(r"\b\w+\b", s_raw.lower()))
    has_causal = bool(s_tokens & CAUSAL_CONNECTIVES)
    quality_bonus = 0.05 if has_causal else 0.0   # small bonus for explanatory writing
    if contradictions:
        quality_bonus = 0.0

    # ── E. Completeness ───────────────────────────────────────────────────────
    completeness = min(1.0, len(s_raw.split()) / max(1, len(r_raw.split())))
    if contradictions:
        completeness *= 0.5

    # ── FINAL SCORE ──────────────────────────────────────────────────────────
    # Weights: Semantic 45% | Concept Coverage 40% | Accuracy 15%
    # Concept coverage now matters significantly — missing concepts = less marks
    total_norm = (
        0.45 * semantic_score +
        0.40 * concept_bonus +
        0.15 * accuracy_score
    )

    # Micro-adjustments (completeness + causal bonus, capped at 5%)
    adjustment = quality_bonus * completeness * 0.05
    total_norm = min(1.0, total_norm + adjustment)

    # Hard cap: 0 concepts matched → circular/off-topic → max 35%
    if len(matched_concepts) == 0 and not contradictions:
        total_norm = min(total_norm, 0.35)

    # Hard cap if answer has contradictions
    if len(contradictions) == 1:
        total_norm = min(total_norm, 0.45)   # max 45% with one factual error

    # Deduct for negative marking
    deduction = len(contradictions) * 0.10
    total_norm = max(0.0, total_norm - deduction)

    final_marks = round(total_norm * max_score, 2)

    # ── Rubric Component Breakdown (for display) ──────────────────────────────
    rubric_components = {
        "Semantic Similarity (45%)": round(semantic_score * 0.45, 4),
        "Concept Coverage (40%)":    round(concept_bonus   * 0.40, 4),
        "Factual Accuracy (15%)":    round(accuracy_score  * 0.15, 4),
    }

    raw_scores = {
        "semantic_score": round(semantic_score, 3),
        "concept_coverage": round(concept_bonus, 3),
        "factual_accuracy": round(accuracy_score, 3),
        "completeness": round(completeness, 3),
        "tfidf_similarity": round(tfidf_capped, 3),
        "ml_score": round(ml_score, 3),
    }

    # ── Feedback ──────────────────────────────────────────────────────────────
    if contradictions:
        feedback = (
            f"Deficient ({final_marks}/{max_score}): Fundamental factual errors detected — "
            f"{'; '.join(contradictions)}. Please review core concepts."
        )
    elif total_norm >= 0.85:
        feedback = "Excellent! Semantically strong answer covering key concepts with high factual accuracy."
    elif total_norm >= 0.65:
        feedback = "Good attempt. Main ideas are correct. Mention more specific technical terms for full marks."
    elif total_norm >= 0.40:
        feedback = "Partial credit. Some correct ideas present but significant concepts are missing."
    else:
        feedback = "Needs improvement. Core technical concepts are missing or answer is off-topic."

    return {
        "total_marks": final_marks,
        "scaled_score": final_marks,
        "max_marks": max_score,
        "max_score": max_score,
        "normalized_score": round(total_norm, 4),
        "components": rubric_components,
        "raw_scores": raw_scores,
        "matched_concepts": matched_concepts[:8],
        "missing_concepts": missing_concepts[:8],
        "errors_detected": contradictions,
        "feedback": feedback,
    }


def build_zero_report(
    reason: str,
    max_score: float,
    missing_concepts: List[str] = None,
    contradictions: List[str] = None,
) -> Dict[str, Any]:
    """Generates a 0-marks report."""
    errors = contradictions if contradictions else [reason]
    return {
        "total_marks": 0.0,
        "scaled_score": 0.0,
        "max_marks": max_score,
        "max_score": max_score,
        "normalized_score": 0.0,
        "components": {
            "Semantic Similarity (45%)": 0.0,
            "Concept Coverage (40%)":    0.0,
            "Factual Accuracy (15%)":    0.0,
        },
        "raw_scores": {
            "semantic_score": 0.0,
            "concept_coverage": 0.0,
            "factual_accuracy": 0.0,
            "completeness": 0.0,
            "tfidf_similarity": 0.0,
            "ml_score": 0.0,
        },
        "matched_concepts": [],
        "missing_concepts": (missing_concepts or [])[:8],
        "errors_detected": errors,
        "feedback": f"Score: 0/{max_score}. {reason}",
    }
