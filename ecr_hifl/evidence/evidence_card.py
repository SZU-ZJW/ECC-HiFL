from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from ..candidates import Candidate
from ..selector.base import SelectionContext


@dataclass
class EvidenceCard:
    candidate_index: int
    level: str
    files: List[str] = field(default_factory=list)
    symbols: List[str] = field(default_factory=list)
    evidence: Dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"candidate_id": self.candidate_index, "level": self.level,
                "files": self.files, "symbols": self.symbols, "evidence": self.evidence}


class EvidenceBuilderBase:
    name = "base"

    def build_all(self, candidates: List[Candidate], ctx: SelectionContext) -> List[dict]:
        return [{"score": 0.0} for _ in candidates]


class EvidenceBuilder:
    def __init__(self, builders: Dict[str, EvidenceBuilderBase]):
        self.builders = builders

    @classmethod
    def from_config(cls, cfg) -> "EvidenceBuilder":
        from .graph_evidence import GraphEvidenceBuilder
        from .semantic_evidence import SemanticEvidenceBuilder
        from .summary_evidence import SummaryEvidenceBuilder
        from .verification_evidence import VerificationEvidenceBuilder

        registry = {"semantic": SemanticEvidenceBuilder, "graph": GraphEvidenceBuilder,
                    "summary": SummaryEvidenceBuilder, "verification": VerificationEvidenceBuilder}
        enabled = set(cfg.enabled_evidence()) | {"semantic"}
        return cls({name: builder(cfg) for name, builder in registry.items() if name in enabled})

    def build_cards(self, candidates: List[Candidate], ctx: SelectionContext) -> List[EvidenceCard]:
        cards = [EvidenceCard(candidate_index=candidate.index, level=candidate.level,
                              files=list(candidate.files),
                              symbols=[loc for locs in candidate.elements.values() for loc in locs])
                 for candidate in candidates]
        for group, builder in self.builders.items():
            try:
                evidence = builder.build_all(candidates, ctx)
                if len(evidence) != len(cards):
                    raise ValueError("evidence count does not match candidate count")
            except Exception as exc:
                fallback = {"score": 0.0, "error": f"{type(exc).__name__}: {exc}"}
                if group == "verification":
                    fallback.update(score=0.5, available=False)
                evidence = [dict(fallback) for _ in candidates]
            for card, value in zip(cards, evidence):
                card.evidence[group] = value
        return cards
