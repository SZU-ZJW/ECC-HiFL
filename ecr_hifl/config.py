from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import yaml


_DEFAULTS: Dict[str, Any] = {
    "level": "file",
    "sample": None,
    "project_file_loc": None,
    "problem_statements": None,
    "pools": {"file": None, "function": None, "line": None},
    "gold": {"file": None, "function": None, "line": None},
    "evidence": {"semantic": True, "graph": True, "summary": True, "verification": False},
    "selector": {
        "type": "rule",
        "weights": {"consistency": 0.30, "semantic": 0.20, "graph": 0.15,
                    "summary": 0.15, "verification": 0.10},
    },
    "use_summary_server": False,
    "use_verification_server": False,
    "use_llm_judge": False,
    "endpoints": {
        "generation": {"base_url": None, "model": None, "api_key_env": "OPENAI_API_KEY"},
        "judge": {"base_url": None, "model": None, "api_key_env": "OPENAI_API_KEY"},
    },
    "output_dir": "results",
}


class ECRConfig:
    def __init__(self, data: Optional[Dict[str, Any]] = None):
        merged = copy.deepcopy(_DEFAULTS)
        if data:
            unknown = set(data) - set(merged)
            if unknown:
                raise ValueError(f"unknown ECC config keys: {', '.join(sorted(unknown))}")
            _deep_update(merged, data)
        for key, value in merged.items():
            setattr(self, key, value)

    @classmethod
    def from_yaml(cls, path: str) -> "ECRConfig":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(yaml.safe_load(handle) or {})

    @classmethod
    def load(cls, path: Optional[str]) -> "ECRConfig":
        return cls.from_yaml(path) if path else cls()

    def enabled_evidence(self) -> List[str]:
        return [key for key, enabled in self.evidence.items() if enabled]

    @property
    def weights(self) -> Dict[str, float]:
        return dict(self.selector.get("weights", {}))

    @property
    def selector_type(self) -> str:
        return self.selector.get("type", "rule")

    def pool_path(self, level: Optional[str] = None) -> str:
        path = self.pools[level or self.level]
        if not path:
            raise ValueError("provide an external candidate pool with --pool or pools.<level>")
        return path

    def gold_path(self, level: Optional[str] = None) -> str:
        path = self.gold[level or self.level]
        if not path:
            raise ValueError("provide external gold annotations with --gold or gold.<level>")
        return path

    def apply_overrides(self, **kwargs) -> "ECRConfig":
        for key, value in kwargs.items():
            if value is None:
                continue
            if key == "evidence_list":
                names = {name.strip() for name in value.split(",") if name.strip()}
                unknown = names - set(_DEFAULTS["evidence"])
                if unknown:
                    raise ValueError(f"unknown evidence groups: {', '.join(sorted(unknown))}")
                self.evidence = {name: name in names or name == "semantic"
                                 for name in _DEFAULTS["evidence"]}
            elif key == "selector_type":
                self.selector = {**self.selector, "type": value}
            else:
                setattr(self, key, value)
        return self


def _deep_update(base: dict, new: dict) -> dict:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base
