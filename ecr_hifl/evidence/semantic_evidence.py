from __future__ import annotations

from collections import Counter
from typing import List

from ..candidates import Candidate
from .evidence_card import EvidenceBuilderBase


def _vote_scores(candidates: List[Candidate]) -> List[float]:
    count = len(candidates)
    if not count:
        return []
    if candidates[0].level == "file":
        locations = [set(candidate.files) for candidate in candidates]
    else:
        locations = [{(path, loc) for path, locs in candidate.elements.items() for loc in locs}
                     for candidate in candidates]
    frequencies = Counter(location for values in locations for location in values)
    return [sum(frequencies[location] for location in values) / (len(values) * count)
            if values else 0.0 for values in locations]


def _tfidf_scores(issue: str, candidates: List[Candidate]) -> List[float]:
    texts = [candidate.raw_text or "" for candidate in candidates]
    if not issue or not any(text.strip() for text in texts):
        return [0.5 for _ in candidates]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        matrix = TfidfVectorizer(max_features=20000).fit_transform([issue] + texts)
        scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        return [float(max(0.0, min(1.0, score))) for score in scores]
    except Exception:
        return [0.5 for _ in candidates]


class SemanticEvidenceBuilder(EvidenceBuilderBase):
    name = "semantic"

    def __init__(self, cfg=None):
        self.cfg = cfg

    def build_all(self, candidates: List[Candidate], ctx) -> List[dict]:
        votes = _vote_scores(candidates)
        similarity = _tfidf_scores(ctx.problem_statement or "", candidates)
        return [{"vote_score": round(vote, 4), "tfidf_score": round(score, 4),
                 "score": round(score, 4)} for vote, score in zip(votes, similarity)]
