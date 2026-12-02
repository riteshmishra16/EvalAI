"""
EvalAI - Multi-Word Technical Concept Extractor & Semantic Matcher
Author: EvalAI Team

Extracts real technical concepts (noun compounds, domain terms) from answers
using alias matching, smart 2-gram filtering, stemming, and sub-word overlap.
"""

import re
from typing import List, Tuple

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "can", "did", "do", "does", "doing", "don", "down", "during", "each", "few", "for",
    "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more", "most", "my", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "causes", "caused", "due", "look", "looks", "like",
    "plain", "also", "such", "using", "used", "use", "between", "helps", "manner"
}

# Words too generic/verbal to form meaningful 2-gram technical concepts
GENERIC_WORDS = {
    # Common verbs (action words that don't name technical concepts)
    "measures", "identifies", "occurs", "learns", "produces", "ensures", "prevents",
    "captures", "results", "leading", "resulting", "identifying", "measure", "identify",
    "predicts", "predicting", "calculating", "makes", "manages", "assigns",
    "maintains", "contains", "defines", "defined", "minimizes", "optimizes", "updates",
    "computes", "named", "called", "described", "noted", "stated", "based",
    "predicted", "identified", "assigned", "included", "provided", "applied",
    "among", "leading", "resulting", "including",
}

# Technical Concept Aliases & Synonyms (most reliable matching)
CONCEPT_ALIASES = {
    # Machine Learning
    "mean squared error": [
        "mean squared error", "mse", "squared error", "mean square error",
        "least squares", "minimizing squared error", "minimizing mse"
    ],
    "best fit line": [
        "best fit line", "line of best fit", "best fitting line",
        "straight line", "regression line", "linear trend line"
    ],
    "supervised learning": [
        "supervised learning", "supervised algorithm", "supervised machine learning",
        "supervised model", "supervised method", "supervised technique"
    ],
    "continuous outcomes": [
        "continuous outcomes", "continuous values", "continuous variables",
        "continuous output", "numerical values", "numeric values", "continuous targets"
    ],
    "overfitting": [
        "overfitting", "overfit", "high variance", "memorizes noise",
        "memorizing noise", "memorizes training"
    ],
    "underfitting": [
        "underfitting", "underfit", "high bias", "too simple", "highly biased"
    ],
    "training data": [
        "training data", "training set", "training dataset"
    ],
    "poor generalization": [
        "poor generalization", "fails to generalize", "poor performance on test",
        "overfits training", "does not generalize"
    ],
    "capture patterns": [
        "capture patterns", "learn patterns", "fit patterns", "model patterns"
    ],
    "true positive": [
        "true positive", "true positives", "tp",
        "predicted positives are actually", "predicted positives that are correct",
        "correctly predicted positive", "correctly classified positive"
    ],
    "positive predictions": [
        "positive predictions", "predicted positives", "positive results",
        "positives we predicted", "predicted as positive"
    ],
    "actual positives": [
        "actual positives", "real positives", "total actual positives",
        "actually positive", "truly positive cases", "total positives"
    ],
    "gradient descent": [
        "gradient descent", "gd", "iterative optimization", "optimization algorithm"
    ],
    "loss function": [
        "loss function", "cost function", "error function", "objective function"
    ],
    "model weights": [
        "model weights", "weights", "parameters", "model parameters"
    ],
    "iterative optimization": [
        "iterative optimization", "iteratively optimize", "iterative update"
    ],
    # Networking
    "dhcp": [
        "dhcp", "dynamic host configuration protocol"
    ],
    "ip addresses": [
        "ip addresses", "ip address"
    ],
    "subnet masks": [
        "subnet masks", "subnet mask", "netmask"
    ],
    "default gateways": [
        "default gateways", "default gateway"
    ],
    "network protocol": [
        "network protocol", "networking protocol"
    ],
    "network configuration": [
        "network configuration", "network settings", "network parameters"
    ],
    # Physics
    "surface tension": [
        "surface tension", "tensile forces", "liquid surface tension"
    ],
    "cohesive forces": [
        "cohesive forces", "cohesion", "cohesive force", "intermolecular forces",
        "molecular attraction", "cohesive attraction"
    ],
    "water molecules": [
        "water molecules", "liquid molecules", "h2o molecules"
    ],
    # Python
    "exception handling": [
        "exception handling", "try except", "error handling", "try catch",
        "handling exceptions", "handle exceptions", "handles exceptions"
    ],
    "runtime errors": [
        "runtime errors", "runtime error", "run time error", "runtime exceptions"
    ],
    "try except": [
        "try except", "try and except", "try catch", "try block", "except block"
    ],
    "finally blocks": [
        "finally blocks", "finally block", "finally clause"
    ],
    "program crashes": [
        "program crashes", "program crash", "crashes", "unexpected crashes",
        "application crash", "prevent crashes"
    ],
    "graceful recovery": [
        "graceful recovery", "graceful degradation", "recover gracefully"
    ],
    "generator": [
        "generator", "generators", "generator function", "generator iterator"
    ],
    "yield keyword": [
        "yield keyword", "yield statement", "yield", "yields"
    ],
    "memory usage": [
        "memory usage", "memory efficiency", "memory efficient", "saves memory",
        "optimizing memory", "memory optimization"
    ],
    "maintaining state": [
        "maintaining state", "maintains state", "preserves state", "state preservation"
    ],
}


def normalize_text(text: str) -> str:
    """Standardizes text: lowercase, remove symbols, normalize hyphens."""
    cleaned = re.sub(r"[\r\n\t]+", " ", str(text).lower())
    cleaned = re.sub(r"[^\w\s\-]", " ", cleaned)
    cleaned = cleaned.replace("-", " ")
    return " ".join(cleaned.split())


def stem_word(w: str) -> str:
    """Lightweight rule-based stemmer."""
    w = w.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    for sfx in ("ing", "ed", "tion", "tional", "ment", "ance", "ence", "able", "ible", "ize", "ise"):
        if w.endswith(sfx) and len(w) - len(sfx) >= 3:
            w = w[:-len(sfx)]
            break
    return w


def stem_text(text: str) -> str:
    """Stems all tokens in a normalized string."""
    return " ".join(stem_word(w) for w in normalize_text(text).split())


def extract_technical_concepts(text: str, question_prompt: str = "") -> List[str]:
    """
    Extracts only real technical concepts — no sentence fragments or grammatical glue.
    Strategy:
      1. Known alias canonical concepts (most reliable)
      2. 2-gram noun compounds (both words are content words, neither is a generic verb)
      3. Standalone salient technical keywords (len >= 4)
    """
    norm = normalize_text(text)
    tokens = norm.split()
    q_norm = normalize_text(question_prompt)
    q_words = set(q_norm.split()) if question_prompt else set()

    concepts = []

    # 1. Match known technical aliases using word-boundary regex
    for canon, aliases in CONCEPT_ALIASES.items():
        if any(re.search(r"\b" + re.escape(alias) + r"\b", norm) for alias in aliases):
            if canon not in concepts:
                concepts.append(canon)

    # 2. Extract 2-gram technical noun compounds
    # Both words must be: not in STOPWORDS, not in GENERIC_WORDS, length >= 3
    for i in range(len(tokens) - 1):
        w1, w2 = tokens[i], tokens[i + 1]
        if (w1 not in STOPWORDS and w2 not in STOPWORDS and
                w1 not in GENERIC_WORDS and w2 not in GENERIC_WORDS and
                len(w1) >= 3 and len(w2) >= 3):
            phrase = f"{w1} {w2}"
            # Skip if it's purely a question-word repetition
            if phrase not in q_norm:
                # Skip if already subsumed by a canonical concept
                if not any(phrase in c for c in concepts):
                    concepts.append(phrase)

    # 3. Add standalone technical keywords (len >= 4, not in question, not generic)
    for w in tokens:
        if (len(w) >= 4 and w not in STOPWORDS and w not in GENERIC_WORDS and
                w not in q_words):
            if not any(w in c.split() for c in concepts):
                concepts.append(w)

    # Deduplicate, preserve order
    return list(dict.fromkeys(concepts))


def _is_negated_in_context(text: str, term: str) -> bool:
    """
    Returns True if `term` appears in `text` but is negated or used incorrectly.
    Checks negation words BEFORE the term (prefix) AND AFTER the term (suffix).
    E.g.:
      - "does not minimize" → prefix negation
      - "model weights are not updated" → suffix negation (term's action is negated)
    """
    t = text.lower()
    term_lower = term.lower()

    negation_words = {"not", "never", "doesn't", "don't", "isn't", "aren't",
                      "wasn't", "won't", "cannot", "can't", "no", "without",
                      "neither", "nor", "fails", "failed", "unable"}

    for m in re.finditer(r"\b" + re.escape(term_lower) + r"\b", t):
        start = m.start()
        end   = m.end()

        # Check up to 6 words BEFORE the term
        prefix_words = t[:start].split()[-6:]
        if any(nw in prefix_words for nw in negation_words):
            return True

        # Check up to 6 words AFTER the term
        suffix_words = t[end:].split()[:6]
        if any(nw in suffix_words for nw in negation_words):
            return True

    return False


def _has_opposite_verb(text: str, concept: str) -> bool:
    """
    Checks if the sentence containing the concept uses an opposite/wrong action verb.
    E.g., concept = 'minimize' but student wrote 'maximize the loss function'.
    """
    t = text.lower()

    OPPOSITE_VERBS = {
        "minimize":  ["maximize", "increase", "maximise"],
        "minimize the loss": ["maximize the loss", "increase the loss"],
        "loss function":     ["reward function", "gain function"],
        "gradient descent":  ["gradient ascent"],
        "supervised":        ["unsupervised"],
        "opposite direction":["same direction", "forward direction"],
        "iterative":         ["one-step", "single step"],
        "model weights":     ["data points", "hyperparameters only"],
    }

    for key, opposites in OPPOSITE_VERBS.items():
        if key in concept.lower():
            for opp in opposites:
                if opp in t:
                    return True
    return False


def match_concepts(student_text: str, target_concepts: List[str]) -> Tuple[List[str], List[str]]:
    """
    Context-aware concept matching:
      1. Find concept in student text (alias / exact / stemmed / token-overlap)
      2. VERIFY it's used correctly — not negated, not with opposite verbs
      3. Only count as matched if used in correct positive context
    """
    s_norm = normalize_text(student_text)
    s_stem = stem_text(student_text)
    s_words = set(s_norm.split())
    s_stem_words = set(s_stem.split())

    matched = []
    missing = []

    for concept in target_concepts:
        found = False
        matched_alias = None  # track which surface form matched

        # 1. Alias match (word-boundary regex)
        if concept in CONCEPT_ALIASES:
            for alias in CONCEPT_ALIASES[concept]:
                if re.search(r"\b" + re.escape(alias) + r"\b", s_norm):
                    found = True
                    matched_alias = alias
                    break
                if not found and re.search(r"\b" + re.escape(stem_text(alias)) + r"\b", s_stem):
                    found = True
                    matched_alias = alias
                    break

        # 2. Direct string or stemmed substring
        if not found:
            c_stem = stem_text(concept)
            if concept in s_norm:
                found = True
                matched_alias = concept
            elif c_stem in s_stem:
                found = True
                matched_alias = concept

        # 3. Multi-word phrase: 60% token overlap
        if not found and " " in concept:
            c_words = [w for w in concept.split() if w not in STOPWORDS and len(w) >= 3]
            if c_words:
                hits = [w for w in c_words if w in s_words or stem_word(w) in s_stem_words]
                if len(hits) / len(c_words) >= 0.6:
                    found = True
                    matched_alias = concept

        # 4. Single-word stemmed match
        if not found and " " not in concept:
            if concept in s_words or stem_word(concept) in s_stem_words:
                found = True
                matched_alias = concept

        # ── Context Validation (negation / opposite verb check) ──────────────
        if found and matched_alias:
            # If the matched term is negated in context → not a real match
            if _is_negated_in_context(s_norm, matched_alias):
                found = False
            # If an opposite/wrong verb is used with this concept → not a real match
            elif _has_opposite_verb(s_norm, concept):
                found = False

        if found:
            matched.append(concept)
        else:
            missing.append(concept)

    return matched, missing
