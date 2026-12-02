"""
EvalAI - Simple & Intuitive Feature Engineering Module
Author: EvalAI Team
Description:
  Extracts easy-to-understand NLP and statistical features
  comparing student answers against reference answers.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import paired_cosine_distances


def calculate_jaccard_similarity(text1: str, text2: str):
    """
    Computes word overlap (Jaccard Similarity) between two texts.
    Returns: (jaccard_score, common_word_count)
    """
    words1 = set(str(text1).lower().split())
    words2 = set(str(text2).lower().split())
    
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    
    similarity = intersection / union if union > 0 else 0.0
    return similarity, intersection


def extract_features(df: pd.DataFrame, vectorizer: TfidfVectorizer = None, is_train: bool = False):
    """
    Extracts 9 easy-to-understand features for answer evaluation:
      1. student_word_count: Total words written by student
      2. ref_word_count: Total words in reference answer
      3. word_diff: Difference in words (|student - ref|)
      4. word_ratio: student words / (ref words + 1)
      5. student_char_count: Character count of student answer
      6. ref_char_count: Character count of reference answer
      7. jaccard_similarity: Keyword overlap percentage (0.0 to 1.0)
      8. common_word_count: Number of shared words
      9. tfidf_similarity: Semantic similarity using TF-IDF (0.0 to 1.0)
    """
    # Handle missing / null text values safely
    student = df["provided_answer"].fillna("").astype(str)
    ref = df["reference_answer"].fillna("").astype(str)
    
    # 1. Length & Count Features
    student_words = student.str.split().str.len()
    ref_words = ref.str.split().str.len()
    word_diff = (student_words - ref_words).abs()
    word_ratio = student_words / (ref_words + 1)
    
    student_chars = student.str.len()
    ref_chars = ref.str.len()
    
    # 2. Keyword Overlap (Jaccard)
    jaccard_results = [calculate_jaccard_similarity(s, r) for s, r in zip(student, ref)]
    jaccard_sim = [res[0] for res in jaccard_results]
    common_words = [res[1] for res in jaccard_results]
    
    # 3. TF-IDF Semantic Similarity
    if is_train:
        vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        vectorizer.fit(pd.concat([student, ref]))
        
    vec_student = vectorizer.transform(student)
    vec_ref = vectorizer.transform(ref)
    
    # Cosine similarity row by row: 1 - paired_cosine_distances
    tfidf_sim = 1 - paired_cosine_distances(vec_student, vec_ref)
    tfidf_sim = np.nan_to_num(tfidf_sim, nan=0.0)
    
    # Combine into a clean DataFrame
    feature_df = pd.DataFrame({
        "student_word_count": student_words,
        "ref_word_count": ref_words,
        "word_diff": word_diff,
        "word_ratio": word_ratio,
        "student_char_count": student_chars,
        "ref_char_count": ref_chars,
        "jaccard_similarity": jaccard_sim,
        "common_word_count": common_words,
        "tfidf_similarity": tfidf_sim
    })
    
    return feature_df, vectorizer
