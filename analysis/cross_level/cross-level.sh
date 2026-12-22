#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -f workspace/eval-sdk/env.sh ]]; then source workspace/eval-sdk/env.sh; fi
driver=analysis/cross_level
test -f workspace/source/e8e89590a1e1/dreamskill_eval/trajectory.py || { echo "Restore e8e89590a1e1 first. See analysis/README.md." >&2; exit 1; }
export PYTHONPATH="$PWD/workspace/source/e8e89590a1e1:$PWD/$driver:$PWD"
python=(uv run --offline --locked --no-sync --no-env-file "$PWD/workspace/eval-sdk/.venv/bin/python" -B)
case "${1:-}" in
  prepare) "${python[@]}" "$driver/study.py" ;;
  test) "${python[@]}" -m pytest -q "$driver/test_cross_level.py" ;;
  board) shift; "${python[@]}" "$driver/board.py" "$@" ;;
  run) shift; "${python[@]}" "$driver/mixed.py" "$@" ;;
  *) echo "Expected prepare, test, board, or run" >&2; exit 2 ;;
esac
