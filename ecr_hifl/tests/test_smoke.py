from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..candidates import Candidate, extract_all_responses, parse_candidates
from ..config import ECRConfig
from ..endpoints import model_client
from ..evidence.evidence_card import EvidenceBuilder, EvidenceCard
from ..evidence.semantic_evidence import _vote_scores
from ..evidence.summary_evidence import SummaryEvidenceBuilder
from ..evidence.verification_evidence import VerificationEvidenceBuilder
from ..eval.metrics import compute_metrics
from ..io_utils import load_structure, save_jsonl
from ..pipeline import run_pipeline, write_results
from ..selector.base import SelectionContext
from ..selector.llm_selector import LLMSelector
from ..selector.rule_selector import RuleSelector


def _response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="ecc-smoke-")
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(load_structure.cache_clear)
        self.root = Path(self.temporary.name)
        structure = {"pkg": {
            "cache.py": {"classes": [], "functions": [
                {"name": "get_cache", "start_line": 1, "end_line": 2}],
                "text": ["def get_cache():", "    return cache"]},
            "config.py": {"classes": [], "functions": [
                {"name": "set_config", "start_line": 1, "end_line": 2}],
                "text": ["def set_config():", "    return config"]},
            "service.py": {"classes": [], "functions": [],
                           "text": ["from pkg.cache import get_cache"]},
        }}
        (self.root / "unit-1.json").write_text(json.dumps({
            "repo": "synthetic", "base_commit": "synthetic", "structure": structure}))
        self.cfg = ECRConfig({"project_file_loc": str(self.root),
                              "output_dir": str(self.root / "output")})
        self.candidates = [Candidate(1, "file", "pkg/cache.py", ["pkg/cache.py"]),
                           Candidate(2, "file", "pkg/config.py", ["pkg/config.py"])]
        self.ctx = SelectionContext(instance_id="unit-1", level="file",
                                    problem_statement="cache get_cache",
                                    structure=load_structure("unit-1", str(self.root)))
        self.ctx.cards = EvidenceBuilder.from_config(self.cfg).build_cards(self.candidates, self.ctx)

    def test_all_levels_and_metrics(self):
        rows = {
            "file": {"file_traj": {"all_responses": ["pkg/cache.py", "pkg/config.py"]}},
            "function": {"related_loc_traj": [{"all_responses": [
                "pkg/cache.py\nfunction: get_cache", "pkg/config.py\nfunction: set_config"]}]},
            "line": {"found_edit_locs": [{"pkg/cache.py": ["line: 2"]},
                                           {"pkg/config.py": ["line: 2"]}]},
        }
        gold = {"file": ["pkg/cache.py"], "function": {"pkg/cache.py:function: get_cache"},
                "line": {"pkg/cache.py": [("line", "2", 2, 2)]}}
        for level, content in rows.items():
            with self.subTest(level=level):
                pool = self.root / f"{level}.jsonl"
                save_jsonl(str(pool), [{"instance_id": "unit-1",
                                        "problem_statement": "cache get_cache", **content}])
                self.cfg.level = level
                self.cfg.pools[level] = str(pool)
                result = run_pipeline(self.cfg, verbose=False)[0]
                self.assertEqual(result["found_files"], ["pkg/cache.py"])
                self.assertEqual(result["ecr"]["candidate_id"], 1)
                self.assertEqual([card["candidate_id"] for card in result["ecr"]["cards"]], [1, 2])
                metric = compute_metrics(level, {"unit-1": result}, {"unit-1": gold[level]})
                self.assertEqual(metric["recall"], 1.0)
                self.assertTrue(Path(write_results(self.cfg, "rule", [result])).is_file())
                self.cfg.sample = 1
                self.assertEqual(run_pipeline(self.cfg, verbose=False)[0]["ecr"]["n_candidates"], 1)
                self.cfg.sample = None

    def test_consistency_averages_distinct_locations(self):
        candidates = [Candidate(1, "file", "", ["a.py", "a.py", "b.py"]),
                      Candidate(2, "file", "", ["a.py"]), Candidate(3, "file", "", [])]
        self.assertEqual(_vote_scores(candidates), [0.5, 2 / 3, 0.0])

    def test_active_weights_and_ties(self):
        selected = RuleSelector(self.cfg.weights).predict(self.candidates, self.ctx)
        self.assertEqual(selected.meta["norm_weights"],
                         {"consistency": 0.375, "semantic": 0.25, "graph": 0.187, "summary": 0.187})
        self.ctx.cards = [EvidenceCard(candidate.index, "file", evidence={"semantic": {
            "vote_score": 0.5, "tfidf_score": 0.5}}) for candidate in self.candidates]
        self.assertEqual(RuleSelector(self.cfg.weights).predict(self.candidates, self.ctx).index, 0)

    def test_unavailable_verification_is_omitted(self):
        self.cfg.evidence["verification"] = True
        self.ctx.cards = EvidenceBuilder.from_config(self.cfg).build_cards(self.candidates, self.ctx)
        selected = RuleSelector(self.cfg.weights).predict(self.candidates, self.ctx)
        self.assertNotIn("verification", selected.meta["active"])

    def test_verification_failure_is_neutral(self):
        self.cfg.use_verification_server = True
        builder = VerificationEvidenceBuilder(self.cfg)
        with patch.object(builder, "_client", return_value=(object(), "test-model")), \
                patch.object(builder, "_query", return_value=(None, 0.5)):
            evidence = builder.build_all(self.candidates, self.ctx)
        self.assertTrue(all(item["available"] and item["score"] == 0.5 for item in evidence))

    def test_online_summary_falls_back_to_structure(self):
        self.cfg.use_summary_server = True
        builder = SummaryEvidenceBuilder(self.cfg)
        with patch.object(builder, "_maybe_llm_summary", return_value=None):
            evidence = builder.build_all(self.candidates, self.ctx)
        self.assertIn("get_cache", evidence[0]["summary"])

    def test_judge_returns_selected_candidate(self):
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kwargs: _response('{"selected_index": 2, "confidence": 0.9}'))))
        judge = LLMSelector(self.cfg)
        with patch.object(judge, "_client_and_model", return_value=(client, "test-model")):
            selected = judge.predict(self.candidates, self.ctx)
        self.assertEqual(selected.index, 1)
        self.assertEqual(selected.fields, self.candidates[1].result_fields())

    def test_invalid_judge_outputs_fall_back_to_rule(self):
        judge = LLMSelector(self.cfg)
        expected = RuleSelector(self.cfg.weights).predict(self.candidates, self.ctx)
        for text in ('{"selected_index": 100}', 'invalid'):
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                create=lambda **kwargs: _response(text))))
            with self.subTest(text=text), \
                    patch.object(judge, "_client_and_model", return_value=(client, "test-model")):
                self.assertEqual(judge.predict(self.candidates, self.ctx).fields, expected.fields)
        with patch.object(judge, "_client_and_model", return_value=(None, None)):
            self.assertEqual(judge.predict(self.candidates, self.ctx).fields, expected.fields)

    def test_line_raw_candidates_take_precedence(self):
        row = {"found_edit_locs": {"fallback.py": ["line: 1"]},
               "edit_loc_traj": {"all_responses": [["pkg/a.py\nline: 10", "pkg/b.py\nline: 20"]]}}
        self.assertEqual(len(extract_all_responses(row, "line")), 2)
        self.assertEqual([candidate.files for candidate in parse_candidates(row, "line", None)],
                         [["pkg/a.py"], ["pkg/b.py"]])

    def test_line_placeholders_map_to_native_files(self):
        row = {"found_files": ["pkg/a.py", "pkg/b.py"],
               "found_edit_locs": [{"pkg/a.py": [""], "pkg/b.py": [""]}],
               "edit_loc_traj": {"response": ["full_path2/example.py\nmethod: target\nline: 20"]}}
        candidate = parse_candidates(row, "line", None)[0]
        self.assertEqual(candidate.elements, {"pkg/b.py": ["function: target", "line: 20"]})

    def test_issue_text_can_be_supplied_externally(self):
        pool, issues = self.root / "pool.jsonl", self.root / "issues.jsonl"
        save_jsonl(str(pool), [{"instance_id": "unit-1", "file_traj": {
            "all_responses": ["pkg/cache.py", "pkg/config.py"]}}])
        save_jsonl(str(issues), [{"instance_id": "unit-1", "problem_statement": "cache get_cache"}])
        self.cfg.pools["file"] = str(pool)
        self.cfg.problem_statements = str(issues)
        self.assertEqual(run_pipeline(self.cfg, verbose=False, num_threads=2)[0]["found_files"], ["pkg/cache.py"])

    def test_judge_client_uses_configured_fallback_and_environment(self):
        self.cfg.endpoints["generation"] = {"base_url": "http://localhost:8000/v1",
                                            "model": "test-model", "api_key_env": "ECC_TEST_KEY"}
        with patch.dict("os.environ", {"ECC_TEST_KEY": "temporary-test-key"}), \
                patch("openai.OpenAI") as constructor:
            client, model = model_client(self.cfg, "judge")
        self.assertIs(client, constructor.return_value)
        self.assertEqual(model, "test-model")
        self.assertEqual(constructor.call_args.kwargs["api_key"], "temporary-test-key")
        self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)


if __name__ == "__main__":
    unittest.main()
