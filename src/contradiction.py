"""
EvalAI - Contradiction Detection Layer
Detects factually and scientifically incorrect claims made by students
that directly contradict the reference answer.

Key Fix: Correctly ignores contrastive/negated usage of opposite words.
e.g., "Unlike classification, regression..." should NOT be flagged.
"""

import re
from typing import List, Tuple

# Technical & Scientific Opposites / Polarities
OPPOSING_POLARITIES = [
    # Machine Learning & Data Science
    ({"supervised"}, {"unsupervised", "self-supervised"}),
    ({"regression"}, {"classification", "clustering", "dimensionality reduction"}),
    ({"continuous", "numerical"}, {"discrete", "categorical", "classes", "categories"}),
    ({"linear"}, {"non-linear", "nonlinear", "decision tree", "decision trees", "random forest", "neural network"}),
    ({"deterministic"}, {"probabilistic", "stochastic", "random"}),
    # Optimization
    ({"minimize", "minimizing", "minimizes"}, {"maximize", "maximizing", "maximizes", "maximise"}),
    ({"loss function", "cost function"}, {"reward function", "gain function", "profit function"}),
    ({"opposite direction", "negative gradient"}, {"same direction", "positive gradient", "forward direction"}),
    ({"gradient descent"}, {"gradient ascent"}),
    # Physics & Electrical Engineering
    ({"connected", "connection"}, {"disconnected", "separated", "gap", "broken"}),
    ({"conductor", "conducting"}, {"insulator", "insulating"}),
    ({"attract", "attracts", "attraction"}, {"repel", "repels", "repulsion"}),
    ({"expand", "expands", "expansion"}, {"contract", "contracts", "shrink", "shrinks", "contraction"}),
    ({"increase", "increases", "rise", "rises", "rising"}, {"decrease", "decreases", "drop", "drops", "falls", "falling"}),
    ({"hot", "hotter", "heat", "heated"}, {"cold", "colder", "cooling", "freezing"}),
    ({"dense", "denser", "density"}, {"less dense", "lighter", "buoyant"}),
    ({"positive"}, {"negative"}),
    ({"permeable"}, {"impermeable"}),
    ({"surface tension"}, {"gravity", "air pressure", "evaporation", "heat alone"}),
]

NEGATION_PATTERNS = [
    r"\bnot\s+([a-zA-Z]+)",
    r"\bnever\s+([a-zA-Z]+)",
    r"\bcannot\s+([a-zA-Z]+)",
    r"\bcan't\s+([a-zA-Z]+)",
    r"\bdoesn't\s+([a-zA-Z]+)",
    r"\bisn't\s+([a-zA-Z]+)",
    r"\baren't\s+([a-zA-Z]+)",
    r"\bwon't\s+([a-zA-Z]+)",
]

# Contrastive markers — if the opposing word follows one of these, it's NOT a factual error
CONTRASTIVE_MARKERS = [
    "unlike", "instead of", "rather than", "not", "never", "neither", "nor",
    "without", "no", "in contrast to", "as opposed to", "different from",
    "contrast to", "contrary to", "not like"
]


def is_contrastive_usage(text: str, word: str) -> bool:
    """
    Returns True if the word appears after a contrastive/negating marker,
    meaning the student is NOT asserting the word as a fact.
    e.g., 'Unlike classification, regression...' -> classification is NOT being asserted.
    """
    t = text.lower()
    w = word.lower()
    # Build pattern: contrastive_marker ... word (within ~5 tokens)
    for marker in CONTRASTIVE_MARKERS:
        # Match marker followed by up to 5 words then the target word
        pattern = r"\b" + re.escape(marker) + r"\b(?:\s+\w+){0,5}\s+" + re.escape(w) + r"\b"
        if re.search(pattern, t):
            return True
    return False


def detect_contradictions(student_text: str, reference_text: str) -> Tuple[List[str], float]:
    """
    Detects direct factual/scientific contradictions between student and reference answers.
    Properly skips contrastive usage (e.g., 'unlike classification...').

    Returns:
      contradictions (List[str]): Explanations of each detected factual error.
      penalty_multiplier (float): Deductions to apply (1.0=clean, 0.25=1 error, 0.0=2+ errors).
    """
    s_clean = str(student_text).lower()
    r_clean = str(reference_text).lower()

    contradictions = []

    # 1. Polarity & Antonym Check
    for set_a, set_b in OPPOSING_POLARITIES:
        # If reference requires A, but student asserted B
        for word_a in set_a:
            if re.search(r"\b" + re.escape(word_a) + r"\b", r_clean):
                for word_b in set_b:
                    if re.search(r"\b" + re.escape(word_b) + r"\b", s_clean):
                        # Skip if student explicitly negated/contrasted B
                        if not is_contrastive_usage(s_clean, word_b):
                            neg_b = re.search(r"\b(not|never|non)\s+" + re.escape(word_b) + r"\b", s_clean)
                            if not neg_b:
                                contradictions.append(
                                    f"Factual Error: Student claimed '{word_b}', but reference specifies '{word_a}'."
                                )

        # Or if reference requires B, but student asserted A
        for word_b in set_b:
            if re.search(r"\b" + re.escape(word_b) + r"\b", r_clean):
                for word_a in set_a:
                    if re.search(r"\b" + re.escape(word_a) + r"\b", s_clean):
                        if not is_contrastive_usage(s_clean, word_a):
                            neg_a = re.search(r"\b(not|never|non)\s+" + re.escape(word_a) + r"\b", s_clean)
                            if not neg_a:
                                contradictions.append(
                                    f"Factual Error: Student claimed '{word_a}', but reference specifies '{word_b}'."
                                )

    # 2. Local Negation Inversions
    for pattern in NEGATION_PATTERNS:
        matches = re.finditer(pattern, s_clean)
        for m in matches:
            negated_verb = m.group(1)
            if re.search(r"\b" + re.escape(negated_verb) + r"\b", r_clean):
                ref_negated = re.search(r"\b(not|never|no)\s+" + re.escape(negated_verb) + r"\b", r_clean)
                if not ref_negated:
                    contradictions.append(
                        f"Contradiction: Student explicitly negated '{negated_verb}', whereas the reference asserts it positively."
                    )

    unique_contradictions = list(dict.fromkeys(contradictions))

    # Penalty calculation
    if len(unique_contradictions) >= 2:
        penalty_score = 0.0   # Total factual collapse
    elif len(unique_contradictions) == 1:
        penalty_score = 0.25  # Severe penalty
    else:
        penalty_score = 1.0   # No contradiction

    return unique_contradictions, penalty_score


if __name__ == "__main__":
    ref = "Linear regression is a supervised learning algorithm that predicts continuous values using a line of best fit."
    s_bad = "Linear regression is an unsupervised classification algorithm using decision trees to predict categories."
    s_contrastive = "Unlike classification, linear regression is supervised and predicts continuous numeric values."

    print("BAD answer:")
    contras, penalty = detect_contradictions(s_bad, ref)
    print("  Contradictions:", contras)
    print("  Penalty:", penalty)

    print("\nCONTRASTIVE answer (should be clean):")
    contras2, penalty2 = detect_contradictions(s_contrastive, ref)
    print("  Contradictions:", contras2)
    print("  Penalty:", penalty2)
