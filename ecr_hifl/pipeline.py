from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from .candidates import parse_candidates
from .config import ECRConfig
from .evidence.evidence_card import EvidenceBuilder
from .io_utils import load_jsonl_by_id, load_problem_statements, load_structure, save_jsonl
from .selector.base import SelectionContext, Selector


def make_selector(cfg: ECRConfig, name: Optional[str] = None) -> Selector:
    name = name or cfg.selector_type
    if name == "rule":
        from .selector.rule_selector import RuleSelector
        return RuleSelector(cfg.weights)
    if name == "llm":
        from .selector.llm_selector import LLMSelector
        return LLMSelector(cfg)
    raise ValueError(f"unknown selector {name!r}; choose rule or llm")


def run_pipeline(cfg: ECRConfig, selector_name: Optional[str] = None, *, limit: Optional[int] = None,
                 num_threads: int = 1, verbose: bool = True) -> List[dict]:
    if cfg.level not in ("file", "function", "line"):
        raise ValueError("level must be file, function, or line")
    if cfg.sample is not None and cfg.sample < 1:
        raise ValueError("sample must be positive")
    if num_threads < 1 or (limit is not None and limit < 1):
        raise ValueError("num_threads and limit must be positive")
    selector_name = selector_name or cfg.selector_type
    selector = make_selector(cfg, selector_name)
    pool = load_jsonl_by_id(cfg.pool_path())
    instance_ids = list(pool)[:limit]
    statements = load_problem_statements(cfg.problem_statements)
    builder = EvidenceBuilder.from_config(cfg)
    if verbose and any(not (statements.get(iid) or pool[iid].get("problem_statement"))
                       for iid in instance_ids):
        print("[warn] missing issue text: semantic evidence uses its neutral fallback")

    def process(instance_id: str) -> dict:
        try:
            row = pool[instance_id]
            structure = load_structure(instance_id, cfg.project_file_loc)
            candidates = parse_candidates(row, cfg.level, structure, sample=cfg.sample)
            ctx = SelectionContext(instance_id=instance_id, level=cfg.level,
                                   problem_statement=statements.get(instance_id) or row.get("problem_statement") or "",
                                   structure=structure)
            ctx.cards = builder.build_cards(candidates, ctx)
            selected = selector.predict(candidates, ctx)
            candidate_id = candidates[selected.index].index if selected.index is not None else None
            return {"instance_id": instance_id, **selected.fields,
                    "ecr": {"selector": selector_name, "level": cfg.level,
                            "chosen_index": selected.index, "candidate_id": candidate_id,
                            "n_candidates": len(candidates), "scores": selected.scores,
                            "meta": selected.meta, "cards": [card.to_dict() for card in ctx.cards]}}
        finally:
            load_structure.cache_clear()

    if num_threads > 1:
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            return list(executor.map(process, instance_ids))
    return [process(instance_id) for instance_id in instance_ids]


def write_results(cfg: ECRConfig, selector_name: str, results: List[dict]) -> str:
    path = os.path.join(cfg.output_dir, f"{cfg.level}_{selector_name}", "loc_outputs.jsonl")
    save_jsonl(path, results)
    return path


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ECC evidence-conditioned candidate selection")
    parser.add_argument("--config", help="ECC YAML configuration")
    parser.add_argument("--level", choices=["file", "function", "line"])
    parser.add_argument("--selector", choices=["rule", "llm"])
    parser.add_argument("--evidence", dest="evidence_list", help="comma list: graph,summary,verification")
    parser.add_argument("--sample", type=int, help="use the first N candidates in the fixed pool")
    parser.add_argument("--pool", help="external candidate JSONL")
    parser.add_argument("--issues", dest="problem_statements", help="external issue-text JSONL")
    parser.add_argument("--gold", help="external gold annotations, used only with --eval")
    parser.add_argument("--project_file_loc", help="external repository-structure directory")
    parser.add_argument("--output_dir")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num_threads", type=int, default=1)
    parser.add_argument("--eval", action="store_true")
    return parser


def main(argv=None):
    args = build_argparser().parse_args(argv)
    cfg = ECRConfig.load(args.config)
    cfg.apply_overrides(level=args.level, sample=args.sample, problem_statements=args.problem_statements,
                        project_file_loc=args.project_file_loc, output_dir=args.output_dir,
                        evidence_list=args.evidence_list, selector_type=args.selector)
    if args.pool:
        cfg.pools[cfg.level] = args.pool
    if args.gold:
        cfg.gold[cfg.level] = args.gold
    if args.eval:
        cfg.gold_path()
    results = run_pipeline(cfg, num_threads=args.num_threads, limit=args.limit)
    path = write_results(cfg, cfg.selector_type, results)
    print(f"wrote {len(results)} predictions -> {path}")
    if args.eval:
        from .eval.metrics import compute_metrics, format_metrics, load_gold
        gold = load_gold(cfg.level, cfg.gold_path())
        predictions = {row["instance_id"]: row for row in results}
        print(format_metrics(compute_metrics(cfg.level, predictions, gold)))


if __name__ == "__main__":
    main()
