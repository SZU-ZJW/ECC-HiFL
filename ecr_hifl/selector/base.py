from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class SelectionContext:
    instance_id: str
    level: str
    problem_statement: str = ""
    structure: Any = None
    cards: Optional[List[Any]] = None


@dataclass
class Selection:
    index: Optional[int]
    fields: dict
    scores: Optional[List[float]] = None
    meta: dict = field(default_factory=dict)


class Selector(ABC):
    name: str = "selector"

    @abstractmethod
    def predict(self, candidates: List, ctx: SelectionContext) -> Selection:
        ...

    @staticmethod
    def empty_fields(level: str) -> dict:
        return {"file": {"found_files": []},
                "function": {"found_files": [], "found_related_locs": {}},
                "line": {"found_files": [], "found_edit_locs": {}}}[level]
