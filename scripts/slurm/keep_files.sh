# Sourced by every sbatch script once the venv is active, from the checkout the job runs in (set -euo pipefail on).
# /scratch.hpc deletes files nobody read for 40 days. Python runs the cached .pyc and only checks that the .py exists,
# so sources imported by every run look unused and get deleted: the uv Python and the venv on 2026-12-10, 36 files of
# the checkout and git objects on 2026-12-13 (HANDOFF section 3). Reading them once per job keeps them. A file already
# gone stops the job here with its name, not with an ImportError on a node that then takes every next job.

# the checkout whose framework the venv imports (editable install); MAF-tools jobs run in a sparse clone without it
MAS_MAIN="${MAS_MAIN:-${MAS_SCRATCH}/Multi-Agent-Framework}"

repos=(.)
[ "$(realpath .)" != "$(realpath "$MAS_MAIN")" ] && repos+=("$MAS_MAIN")
for repo in "${repos[@]}"; do
  gone=$(git -C "$repo" ls-files --deleted)
  if [ -n "$gone" ]; then
    echo "files deleted from $(realpath "$repo") (scratch purge? HANDOFF section 3):" >&2
    echo "$gone" >&2
    exit 1
  fi
  dirs=()
  for d in framework scripts configs prompts; do
    [ -d "$repo/$d" ] && dirs+=("$repo/$d")
  done
  find "${dirs[@]}" -type f -not -path '*/__pycache__/*' -print0 | xargs -0 -r cat > /dev/null
done

envs=()
for d in "$MAS_VENV" "$MAS_SCRATCH/python"; do
  [ -d "$d" ] && envs+=("$d")
done
find "${envs[@]}" -name '*.py' -print0 | xargs -0 -r cat > /dev/null

if ! python -c "import encodings, torch, framework.engine.engine" > /dev/null 2>&1; then
  echo "broken Python environment (scratch purge? HANDOFF section 3):" >&2
  python -c "import encodings, torch, framework.engine.engine" || true
  exit 1
fi
