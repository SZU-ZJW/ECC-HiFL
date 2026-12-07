# Code Ocean: reproduce one paper result

This capsule reruns Table III, SWE-bench Lite, file localization at candidate budget N=7, from the paper **Evidence-Conditioned Candidate Selection for Reliable Repository-Level Fault Localization**. It includes all 300 Lite instances. The expected Recall values are 57.3% for First and 64.7% for the offline ECC rule selector, with a gain of 7.3 percentage points calculated from unrounded values.

The code archive and data archive are separate. No dataset is committed to GitHub. The capsule recalculates evidence and selection from the original issue texts and raw candidate responses; historical predictions are not input to this run.

## Capsule layout

```text
/code/
  run
  codeocean/
  ecr_hifl/
/data/
  ecc_hifl_lite_file_n7/
    pool.jsonl
    issues.jsonl
    gold.jsonl
    manifest.json
    SHA256SUMS
    repo_structures/
/results/
```

Import the code into `/code`. Extract the separate data archive into `/data`, keeping the `ecc_hifl_lite_file_n7` directory. Select a Python 3.11 environment; the validated interpreter is Python 3.11.11. Install the exact packages from `requirements.lock.txt` during environment setup, or use `codeocean/postInstall` in the Code Ocean environment editor. The complete capsule bundle also supplies this script as `environment/postInstall`. Select `/code/run` as the file to run. The driver requires the locked package versions and uses only CPU resources.

## Local execution

After installing the locked environment, arrange the same sibling `code` and `data` directories and run:

```bash
cd code
./run
```

For another directory layout:

```bash
ECC_DATA_ROOT=/path/to/ecc_hifl_lite_file_n7 \
ECC_RESULTS_ROOT=/path/to/results \
ECR_PYTHON=/path/to/python \
./run
```

No API keys, model endpoints, GPU, Docker daemon, network access, or interactive input are needed during execution. Dependency installation belongs to the environment build phase.

## Outputs

`paper_table3_lite_file.csv` and `paper_table3_lite_file.md` compare the recalculated recalls with the paper. `metrics.json` includes all metrics and per-instance scores. `file_first/loc_outputs.jsonl` and `file_rule/loc_outputs.jsonl` contain generated predictions; Rule outputs include the freshly computed evidence cards. `run_manifest.json` records dependency versions, source and input checksums, and the comparison status. A local CPU validation took approximately 43 seconds; runtime depends on the selected machine.

The driver checks the hashes and all 300 instance IDs before running. It exits unsuccessfully if data integrity, environment versions, evidence computation, or agreement with the specified paper results fails. Gold is used only after selection for evaluation.

## Data provenance and scope

The separate data package contains the paper's Lite issue cohort, the first up to seven original file-localization responses for each issue, file-level gold annotations, and derived repository structures. The structures retain all paths, symbol metadata, the first five source lines, and later import-containing lines. Those are the source fields accessed by this offline experiment; full source bodies and unrelated annotations are excluded. Repository commits and original artifact hashes are recorded in `manifest.json`.

All 300 selected indices and predicted file lists match the archived experiment; 299 score vectors also match within 1e-5. For `mwaskom__seaborn-2848`, the saved generation prompt describes a different issue than the benchmark record with that ID. This package keeps the ID-matched benchmark issue text. Its scores differ from the archived vector, while its selected candidate and all aggregate metrics are unchanged. The data manifest records this discrepancy.

The compact structures serve this offline file-level experiment and cannot replace complete repositories for patch generation, online source summaries, or other studies. This capsule covers one Table III row; the remaining paper experiments are outside its scope.
