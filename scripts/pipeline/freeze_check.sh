#!/usr/bin/env bash
# Check the freeze commit named in PRESPEC.frozen (run locally, in the git repository):
# (1) it contains every path needed for the test session; (2) the working tree equals it for
# code and frozen inputs (git diff --quiet FREEZE -- ...). Exit 1 on any failure.
# Display code (PRESPEC section 1: scripts/make_figures.py, scripts/make_gif.py,
# src/fth/figures.py) computes no reported number and may change after the freeze (logged in
# PRESPEC section 8): it must exist in the freeze commit but is left out of comparison (2).
# Usage: bash scripts/pipeline/freeze_check.sh [--allow-diff]   (--allow-diff: report (2) only)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
allow=0; [ "${1:-}" = --allow-diff ] && allow=1
grep -Eqx '[0-9a-f]{40}' PRESPEC.frozen 2> /dev/null || { echo "PRESPEC.frozen missing or malformed"; exit 1; }
F=$(cat PRESPEC.frozen)
git cat-file -e "$F^{commit}" 2> /dev/null || { echo "freeze commit $F not in this repository"; exit 1; }
REQUIRED=(scripts/pipeline/run_session2.sh scripts/pipeline/arms.tsv src/fth configs/lf
          results/main_recipe.json results/prior_train.json results/w0_gate.json
          requirements-gpu.txt pyproject.toml PRESPEC.md weights.sha256)
DISPLAY_FILES=(scripts/make_figures.py scripts/make_gif.py src/fth/figures.py)
REQUIRED+=("${DISPLAY_FILES[@]}")
miss=()
for p in "${REQUIRED[@]}"; do git cat-file -e "$F:$p" 2> /dev/null || miss+=("$p"); done
if [ "${#miss[@]}" -gt 0 ]; then
  echo "freeze commit $F lacks: ${miss[*]}"; exit 1
fi
if git show "$F:PRESPEC.md" | grep -q 'Status: DRAFT'; then
  echo "PRESPEC.md at the freeze commit is still a draft"; exit 1
fi
FROZEN_PATHS=(src scripts configs results/main_recipe.json results/prior_train.json pyproject.toml
              weights.sha256)
mapfile -t reqs < <(git ls-tree --name-only "$F" | grep -E '^requirements.*\.txt$' || true)
# a display file left out of the comparison must stay a regular file (not a symlink or a
# directory) when present; a deleted one is allowed (reported below)
for p in "${DISPLAY_FILES[@]}"; do
  if { [ -e "$p" ] || [ -L "$p" ]; } && ! { [ -f "$p" ] && [ ! -L "$p" ]; }; then
    echo "display file $p is not a regular file (a symlink or a directory); refusing"
    [ "$allow" = 1 ] && { echo "(--allow-diff: continuing)"; exit 0; }
    exit 1
  fi
done
NOT_DISPLAY=()
for p in "${DISPLAY_FILES[@]}"; do NOT_DISPLAY+=(":(exclude)$p"); done
if ! git diff --quiet "$F" -- "${FROZEN_PATHS[@]}" "${reqs[@]}" "${NOT_DISPLAY[@]}"; then
  echo "the working tree differs from the freeze commit $F in code or frozen inputs:"
  git diff --stat "$F" -- "${FROZEN_PATHS[@]}" "${reqs[@]}" "${NOT_DISPLAY[@]}" | tail -n 20
  [ "$allow" = 1 ] && { echo "(--allow-diff: continuing)"; exit 0; }
  exit 1
fi
untracked=$(git ls-files --others --exclude-standard -- "${FROZEN_PATHS[@]}" | head -n 5)
if [ -n "$untracked" ]; then
  echo "untracked files under frozen paths (not in the freeze commit):"; echo "$untracked"
  [ "$allow" = 1 ] && { echo "(--allow-diff: continuing)"; exit 0; }
  exit 1
fi
if ! git diff --quiet "$F" -- "${DISPLAY_FILES[@]}"; then
  echo "display code changed since the freeze (allowed; log it in PRESPEC section 8):"
  git diff --stat "$F" -- "${DISPLAY_FILES[@]}" | tail -n 5
fi
echo "freeze check OK: $F"
