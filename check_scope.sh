#!/bin/bash
# Fail unless every change since BASE touches only the ODN attention. Checks the commits BASE..HEAD, staged and
# unstaged edits, and new untracked files.
# usage: ./check_scope.sh [BASE]   (default: the baseline commit in the first data row of results.tsv, else HEAD)
set -euo pipefail
cd "$(dirname "$0")"

ALLOWED='^custom_models/oscillatory_delta_net/(oscillatory_delta_net\.py|transport\.py|frequency_initialization\.py|ops/.*)$'
IGNORED='^(results\.tsv|run\.log)$'  # experiment-loop outputs, never committed

base="${1:-}"
if [ -z "$base" ] && [ -f results.tsv ]; then
  base=$(awk -F'\t' 'NR == 2 {print $1}' results.tsv)
fi
base="${base:-HEAD}"
git rev-parse --verify --quiet "$base^{commit}" > /dev/null || { echo "check_scope: unknown base '$base'" >&2; exit 2; }

changed=$( { git diff --name-only "$base" HEAD; git diff --name-only HEAD; git ls-files --others --exclude-standard; } \
  | sort -u | grep -Ev "$IGNORED" || true)
bad=$(printf '%s\n' "$changed" | grep -Ev "$ALLOWED" | grep -v '^$' || true)

if [ -n "$bad" ]; then
  echo "check_scope: FAIL. Only the ODN attention may change (oscillatory_delta_net.py, transport.py," >&2
  echo "frequency_initialization.py, ops/ in custom_models/oscillatory_delta_net/). Changed outside it since $base:" >&2
  printf '  %s\n' $bad >&2
  exit 1
fi
echo "check_scope: OK (changes since $base are inside the ODN attention)"
