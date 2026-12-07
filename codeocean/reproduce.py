from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys
import time

from ecr_hifl.config import ECRConfig
from ecr_hifl.eval.metrics import file_metrics, load_file_gold
from ecr_hifl.io_utils import load_jsonl_by_id, save_jsonl
from ecr_hifl.pipeline import run_pipeline, write_results


EXPECTED = {"first": 172 / 300, "rule": 194 / 300}
EXPERIMENT = "table3_lite_file_n7"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_data(data: Path) -> dict:
    checksum_file = data / "SHA256SUMS"
    if not checksum_file.is_file():
        raise FileNotFoundError(f"extract the separate paper data archive into {data}")
    verified = set()
    for line in checksum_file.read_text().splitlines():
        digest, name = line.split("  ", 1)
        source = data / name
        path = source.resolve()
        if not path.is_relative_to(data) or source.is_symlink():
            raise ValueError(f"invalid data path: {name}")
        if file_hash(path) != digest:
            raise ValueError(f"data checksum mismatch: {name}")
        verified.add(name)
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["schema_version"] != 1 or manifest["experiment_id"] != EXPERIMENT:
        raise ValueError("this driver requires the Table III Lite file N=7 data package")
    ids = [row["instance_id"] for row in manifest["instances"]]
    if len(ids) != 300 or len(set(ids)) != 300:
        raise ValueError("the published table row requires all 300 distinct Lite instances")
    required = {"manifest.json", "pool.jsonl", "issues.jsonl", "gold.jsonl"}
    required.update(f"repo_structures/{instance_id}.json" for instance_id in ids)
    if not required <= verified:
        raise ValueError("checksum manifest does not cover every required input")
    for name in ("pool.jsonl", "issues.jsonl", "gold.jsonl"):
        if set(load_jsonl_by_id(str(data / name))) != set(ids):
            raise ValueError(f"instance IDs do not match the paper cohort: {name}")
    return manifest


def verify_environment(directory: Path) -> dict:
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("use Python 3.11 and the supplied locked environment")
    versions = {}
    for line in (directory / "requirements.lock.txt").read_text().splitlines():
        name, expected = line.split("==", 1)
        installed = importlib.metadata.version(name)
        if installed != expected:
            raise RuntimeError(f"environment mismatch: {name}=={installed}; install {name}=={expected}")
        versions[name] = installed
    return versions


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce paper Table III: Lite file localization, N=7")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    data, output = args.data.resolve(), args.results.resolve()
    if output == data or output.is_relative_to(data):
        raise ValueError("results must be written outside the input data directory")
    directory = Path(__file__).resolve().parent
    versions = verify_environment(directory)
    manifest = verify_data(data)
    output.mkdir(parents=True, exist_ok=True)
    cfg = ECRConfig.from_yaml(str(directory / "table3.yaml"))
    if cfg.use_llm_judge or cfg.use_summary_server or cfg.use_verification_server:
        raise ValueError("this paper experiment must run without model APIs")
    cfg.pools["file"] = str(data / "pool.jsonl")
    cfg.problem_statements = str(data / "issues.jsonl")
    cfg.project_file_loc = str(data / "repo_structures")
    cfg.output_dir = str(output)
    print("Recomputing Table III: SWE-bench Lite, file level, N=7, 300 instances", flush=True)
    predictions = run_pipeline(cfg, num_threads=1)
    if len(predictions) != 300:
        raise ValueError("the selector did not produce all 300 predictions")
    first = []
    for row in predictions:
        cards = row["ecr"]["cards"]
        if not cards or not 1 <= len(cards) <= 7:
            raise ValueError(f"invalid candidate pool: {row['instance_id']}")
        if any(value.get("error") for card in cards for value in card["evidence"].values()):
            raise RuntimeError(f"evidence computation failed: {row['instance_id']}")
        first.append({"instance_id": row["instance_id"], "found_files": cards[0]["files"]})
    write_results(cfg, "rule", predictions)
    save_jsonl(str(output / "file_first/loc_outputs.jsonl"), first)
    gold = load_file_gold(str(data / "gold.jsonl"))
    metrics = {}
    for method, rows in (("first", first), ("rule", predictions)):
        metrics[method] = file_metrics({row["instance_id"]: row for row in rows}, gold)
        if metrics[method]["n"] != 300:
            raise ValueError("gold/prediction overlap must contain all 300 instances")
    write_json(output / "metrics.json", metrics)
    matches = {method: abs(metrics[method]["recall"] - value) < 1e-12
               for method, value in EXPECTED.items()}
    gain = (metrics["rule"]["recall"] - metrics["first"]["recall"]) * 100
    with (output / "paper_table3_lite_file.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "instances", "candidate_budget", "recall", "recall_percent",
                         "paper_recall_percent", "matches_paper"])
        for method in EXPECTED:
            writer.writerow([method, 300, 7, metrics[method]["recall"],
                             metrics[method]["recall"] * 100, EXPECTED[method] * 100, matches[method]])
    report = ("# Table III reproduction: SWE-bench Lite, N=7, file level\n\n"
              "| Method | Recomputed Recall (%) | Paper Recall (%) | Matches |\n"
              "| --- | ---: | ---: | --- |\n")
    for method in EXPECTED:
        report += f"| {method} | {metrics[method]['recall']*100:.1f} | {EXPECTED[method]*100:.1f} | {matches[method]} |\n"
    report += f"\nGain from unrounded values: {gain:+.1f} percentage points.\n"
    report += "\nAll 300 instances were reranked from raw candidates. No model API, GPU, or historical predictions were used as inputs.\n"
    (output / "paper_table3_lite_file.md").write_text(report)
    code_root = directory.parent
    sources = list((code_root / "ecr_hifl").rglob("*.py"))
    sources.extend([Path(__file__), directory / "table3.yaml", directory / "requirements.lock.txt",
                    code_root / "run"])
    write_json(output / "run_manifest.json", {
        "experiment_id": EXPERIMENT, "python": platform.python_version(), "packages": versions,
        "source_sha256": {path.relative_to(code_root).as_posix(): file_hash(path)
                          for path in sorted(sources)},
        "data_checksums_sha256": file_hash(data / "SHA256SUMS"),
        "paper": manifest["paper"], "instances": 300, "candidate_budget": 7,
        "selector": "rule", "api_calls": 0, "matches_paper": matches,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    })
    print(report, flush=True)
    if not all(matches.values()):
        raise RuntimeError("recomputed metrics differ from the published paper row; inspect results")
    print(f"PASS: paper results reproduced; artifacts saved to {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
