# ECC-HiFL

Core implementation of **Evidence-Conditioned Candidate Selection for Reliable Repository-Level Fault Localization**. This repository contains the ECC method described in Section IV of the paper: candidate parsing, aligned evidence cards, rule selection, and evidence-conditioned LLM judging at file, function, and line level. The Python package retains the name `ecr_hifl`.

ECC consumes a fixed candidate pool produced by a host localizer. It preserves candidate order, selects one candidate, and returns its localization fields. The host controls candidate generation and propagation between localization stages.

## Method

```text
External issue text + repository structure + fixed candidate pool
                              |
                     aligned evidence cards
                              |
                   Rule selector / LLM Judge
                              |
                    selected localization
```

| Signal | Implementation | Default weight |
| --- | --- | ---: |
| Consistency | Average pool frequency of distinct files or file–element pairs | 0.30 |
| Semantic relevance | Issue–candidate TF-IDF cosine similarity, at most 20,000 features | 0.20 |
| Graph | Mean file-import degree, min–max normalized within each issue | 0.15 |
| Summary | Structural or model-generated code summary; normalized issue–summary identifier overlap | 0.15 |
| Verification | Optional model-based modification plausibility | 0.10 |

Rule selection renormalizes weights over active signals and selects the highest-scoring candidate. Ties select the first presented candidate. Missing Graph/Summary scores are zero. Unusable semantic inputs return 0.5. Disabled or unavailable Verification is omitted; a failed Verification call returns 0.5. Failed online summaries use structural summaries. Unavailable, invalid, or out-of-range Judge responses fall back to Rule.

The Judge receives the issue, candidate locations, consistency, similarity, graph scores, and up to 200 summary characters. Summary and Verification calls use temperature zero and output limits of 256 and 200 tokens, respectively. No selector training is required.

## Layout

```text
configs/ecc.yaml          Main-method configuration
run_ecr.sh                Selection, evaluation, and offline checks
ecr_hifl/
  candidates.py           Parse native HiFL candidate-pool formats
  coreutils.py            Required Agentless-derived parsing helpers
  config.py               ECC settings
  endpoints.py            Optional OpenAI-compatible clients
  pipeline.py             Candidate-to-selection pipeline
  io_utils.py             External input and result IO
  evidence/               Consistency, semantic, graph, summary, verification
  selector/               Rule and evidence-conditioned LLM Judge
  eval/                   Localization metrics
  tests/                  Offline checks with temporary synthetic inputs
```

## Installation

Use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_ecr.sh smoke
```

The smoke checks create small synthetic inputs in an operating-system temporary directory and remove them afterward. They require no datasets, model endpoints, GPU, or Docker. Set `ECR_PYTHON=/path/to/python` to choose another interpreter.

## API requirements

**The default Rule configuration runs offline and does not require an API key or a model endpoint.**

| Mode | Model API required? | Inputs |
| --- | --- | --- |
| `./run_ecr.sh smoke` | No | Temporary synthetic inputs are generated automatically |
| Rule selection with the default configuration | No | External candidate pool, issue text, and repository structure |
| Localization evaluation | No | External predictions and gold annotations |
| Online summaries, Verification, or LLM Judge | Yes | A configured OpenAI-compatible endpoint, which can be a locally hosted model service |

All online switches in `configs/ecc.yaml` are disabled by default. To use LLM Judge, configure an endpoint and set `use_llm_judge: true` in addition to passing `--selector llm`. If judging is disabled or unavailable, selection falls back to Rule and records the fallback in `ecr.meta`.

Candidate generation is performed by the external host localizer and may require its own model service; it is separate from running ECC over an existing pool.

## External inputs

**No datasets, candidate pools, repository snapshots, gold annotations, checkpoints, cached evidence, or experiment results are included.** Supply your own inputs outside the repository. The code does not download benchmark data automatically.

Each candidate-pool JSONL record has an `instance_id` and the native candidate fields:

| Level | Candidate field | Selected output |
| --- | --- | --- |
| `file` | `file_traj.all_responses`: list of file-list responses | `found_files` |
| `function` | `related_loc_traj[].all_responses`: file and `function:` / `class:` / `variable:` locations | `found_related_locs` |
| `line` | `found_edit_locs`: list of file-to-location mappings, or raw responses under `edit_loc_traj` | `found_edit_locs` |

Issue text can be supplied as `problem_statement` in each pool record or through `--issues`, pointing to a JSONL file with `instance_id` and `problem_statement`. External issue text takes precedence.

Repository structures are read from `<structure-directory>/<instance_id>.json`. Each document contains `repo`, `base_commit`, and `structure`. The structure is a nested directory mapping whose file leaves contain `text` (source lines), `classes`, and `functions`. Symbols use `name`, `start_line`, and `end_line`; classes can contain `methods`. The host should provide the structure for the candidate pool's base commit. Missing structures produce zero Graph/Summary evidence. The bundled parser targets Python HiFL pool formats; other hosts or languages require an adapter to this representation.

## Selection

All paths below refer to files you prepare externally:

```bash
./run_ecr.sh select \
  --config configs/ecc.yaml \
  --level file \
  --selector rule \
  --pool /path/to/external/file-pool.jsonl \
  --issues /path/to/external/issues.jsonl \
  --project_file_loc /path/to/external/repo-structures \
  --sample 30 \
  --output_dir /path/to/external/results
```

Use `--level function` or `--level line` with the corresponding pool. `--sample N` uses the first N candidates without reordering them. Configuration paths are resolved relative to the current working directory. `--evidence graph,summary,verification` controls optional evidence groups; consistency and semantic relevance are always constructed together.

The result is written to `<output_dir>/<level>_<selector>/loc_outputs.jsonl`. Native localization fields are accompanied by `ecr` metadata: `chosen_index` is zero-based, `candidate_id` and evidence-card IDs are one-based, and cards remain aligned with the input pool. Metadata also records scores and any Judge fallback.

For online evidence or judging, copy `configs/ecc.yaml` to a private configuration outside the repository. Set `endpoints.generation.base_url` / `model` for summaries and Verification, and `endpoints.judge.base_url` / `model` for the Judge. If the Judge endpoint is unset, it uses the generation endpoint. API keys are read from the environment variable named by `api_key_env`, defaulting to `OPENAI_API_KEY`.

Enable `use_summary_server`, `use_verification_server`, or `use_llm_judge` as needed. Verification also requires `evidence.verification: true`. Run with `--selector llm` for judging. Model calls have a 20-second timeout and no automatic retries.

## Optional localization evaluation

```bash
./run_ecr.sh eval \
  --level file \
  --pred /path/to/external/results/file_rule/loc_outputs.jsonl \
  --gold /path/to/external/modified-files.jsonl
```

Alternatively, add `--eval --gold /path/to/external/gold.jsonl` to selection. Gold annotations are read only for evaluation and never passed to selectors. File gold records contain `instance_id` and `modified_files`; function/line annotations use the upstream `result.code_elements` format. The evaluator retains the upstream matching conventions and aggregates over overlapping prediction/gold IDs, reporting the evaluated count. This reduced repository does not reproduce the paper's complete experiment campaign.

## Code Ocean paper-result reproduction

The [Code Ocean driver](codeocean/README.md) reproduces Table III, SWE-bench Lite file localization at N=7, using the separate paper-data archive. It runs all 300 instances without APIs or a GPU and checks the published recalls: First 57.3%, offline ECC Rule 64.7%.

Place this repository in `code/` and the separate `ecc_hifl_lite_file_n7` data directory in the sibling `data/` folder. Install `codeocean/requirements.lock.txt` with Python 3.11 during environment setup, then execute `./run`. Results are saved in the sibling `results/` directory. Data and generated results remain outside Git.

## Acknowledgements

Candidate parsing and repository-structure helpers derive from [Agentless](https://github.com/OpenAutoCoder/Agentless) and the HiFL/HiLoRM pipeline. The implementation here focuses on the ECC selection module.
