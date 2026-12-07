from __future__ import annotations

import re
from typing import Dict, List, Optional

from ..candidates import Candidate
from ..io_utils import RepoStructure
from .evidence_card import EvidenceBuilderBase

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def _tokens(text: str) -> set:
    return {t.lower() for t in _TOKEN_RE.findall(text or "")}


def _leading_docstring(lines: List[str]) -> str:
    for ln in lines[:5]:
        s = ln.strip()
        if s.startswith(('"""', "'''")):
            return s.strip("\"'")
    return ""


def structural_summary(structure: RepoStructure, files: List[str], max_files: int = 5) -> str:
    parts = []
    symbols_by_file = structure.symbols_by_file
    text_by_file = structure.file_text
    for f in files[:max_files]:
        syms = symbols_by_file.get(f, [])
        names = [s["name"] for s in syms if s["kind"] in ("class", "function")][:12]
        doc = _leading_docstring(text_by_file.get(f, []))
        parts.append(f"{f}: " + ", ".join(names) + (f" -- {doc}" if doc else ""))
    return "\n".join(parts)


class SummaryEvidenceBuilder(EvidenceBuilderBase):
    name = "summary"

    def __init__(self, cfg=None):
        self.cfg = cfg
        self.use_server = bool(getattr(cfg, "use_summary_server", False)) if cfg else False

    def build_all(self, candidates: List[Candidate], ctx) -> List[dict]:
        structure: Optional[RepoStructure] = ctx.structure
        if structure is None or not candidates:
            return [{"score": 0.0} for _ in candidates]
        issue_tok = _tokens(ctx.problem_statement)
        raw, rich = [], []
        for c in candidates:
            summary = structural_summary(structure, list(dict.fromkeys(c.files)))
            if self.use_server:
                summary = self._maybe_llm_summary(structure, c, ctx) or summary
            stok = _tokens(summary)
            overlap = len(issue_tok & stok) / len(issue_tok | stok) if (issue_tok | stok) else 0.0
            raw.append(overlap)
            rich.append({"summary": summary[:600], "summary_match": round(overlap, 4)})
        lo, hi = (min(raw), max(raw)) if raw else (0.0, 0.0)
        span = (hi - lo) or 1.0
        for r, v in zip(rich, raw):
            r["score"] = round((v - lo) / span, 4)
        return rich

    def _maybe_llm_summary(self, structure, candidate, ctx) -> Optional[str]:
        try:
            from ..coreutils import get_repo_files
            from ..endpoints import model_client

            client, model = model_client(self.cfg, "generation")
            if client is None:
                return None
            files = list(dict.fromkeys(candidate.files))[:2]
            code = get_repo_files(structure.structure, files)
            blob = "\n\n".join(f"### {path}\n{code[path][:6000]}" for path in files if path in code)
            prompt = ("Summarize these Python file(s) for bug localization. List the main "
                      "responsibility and key classes/functions in <=120 words.\n\n" + blob)
            response = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=256, temperature=0.0,
            )
            return response.choices[0].message.content
        except Exception:
            return None
