from __future__ import annotations

from typing import Dict, List

from .base import Selection, SelectionContext, Selector


def _features(card) -> Dict[str, float]:
    semantic = card.evidence.get("semantic", {})
    return {"consistency": float(semantic.get("vote_score", 0.0)),
            "semantic": float(semantic.get("tfidf_score", 0.0)),
            "graph": float(card.evidence.get("graph", {}).get("score", 0.0)),
            "summary": float(card.evidence.get("summary", {}).get("score", 0.0)),
            "verification": float(card.evidence.get("verification", {}).get("score", 0.5))}


def _active_keys(cards: List) -> List[str]:
    keys = ["consistency", "semantic"]
    for group in ("graph", "summary"):
        if any(group in card.evidence for card in cards):
            keys.append(group)
    if any(card.evidence.get("verification", {}).get("available") for card in cards):
        keys.append("verification")
    return keys


class RuleSelector(Selector):
    name = "rule"

    def __init__(self, weights: Dict[str, float]):
        self.weights = dict(weights)

    def predict(self, candidates: List, ctx: SelectionContext) -> Selection:
        if not candidates or not ctx.cards:
            return Selection(index=None, fields=self.empty_fields(ctx.level))
        if len(ctx.cards) != len(candidates):
            raise ValueError("evidence cards must align with candidates")
        active = _active_keys(ctx.cards)
        total = sum(self.weights.get(key, 0.0) for key in active) or 1.0
        normalized = {key: self.weights.get(key, 0.0) / total for key in active}
        scores = [sum(normalized[key] * _features(card)[key] for key in active)
                  for card in ctx.cards]
        best = max(range(len(scores)), key=lambda index: scores[index])
        return Selection(index=best, fields=candidates[best].result_fields(),
                         scores=[round(score, 5) for score in scores],
                         meta={"active": active,
                               "norm_weights": {key: round(value, 3) for key, value in normalized.items()}})
