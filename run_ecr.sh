#!/usr/bin/env bash
set -euo pipefail

ECR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ECR_PYTHON="${ECR_PYTHON:-${HILORM_PYTHON:-python}}"
export PYTHONPATH="$ECR_ROOT${PYTHONPATH:+:$PYTHONPATH}"

CMD="${1:-help}"
if [ "$#" -gt 0 ]; then
    shift
fi

case "$CMD" in
    select) exec "$ECR_PYTHON" -m ecr_hifl.pipeline "$@" ;;
    eval) exec "$ECR_PYTHON" -m ecr_hifl.eval.evaluate "$@" ;;
    smoke) exec "$ECR_PYTHON" -m ecr_hifl.tests.test_smoke "$@" ;;
    help|-h|--help)
        cat <<'USAGE'
Usage: ./run_ecr.sh <command> [arguments]

Commands:
  select  Select from an external file/function/line candidate pool.
  eval    Evaluate predictions against external gold annotations.
  smoke   Run offline checks using temporary synthetic inputs.

Use ./run_ecr.sh select --help or ./run_ecr.sh eval --help for options.
Set ECR_PYTHON to select a Python interpreter.
USAGE
        ;;
    *) printf 'Unknown command: %s\n' "$CMD" >&2; exit 1 ;;
esac
