#!/usr/bin/env bash
# Regenerate the internal development log (assets/devlog, not part of the submission) from the current
# experiment records, compile it locally (tectonic) and push without triggering GitHub Actions.
# Usage: bash scripts/refresh_dev_report.sh "<commit message>"
set -euo pipefail
REPO=${MANYWORLDS_REPO}
cd "$REPO"
python scripts/build_dev_report.py
(cd assets/devlog && TECTONIC_CACHE_DIR=${MANYWORLDS_TOOLS}/tex/cache \
  tectonic -X compile devlog.tex > /dev/null)
git add assets/devlog/fig/dev assets/devlog/development.tex assets/devlog/devlog.tex
git add -f assets/devlog/devlog.pdf
MSG="${1:-Refresh development report}"
git commit -q -m "$MSG [skip ci]" || { echo "nothing to commit"; exit 0; }
# Paper updates intentionally use [skip ci]; keep the locally compiled PDF.
GIT_TERMINAL_PROMPT=0 git -c rebase.autoStash=true pull -q --rebase -X theirs origin main
GIT_TERMINAL_PROMPT=0 git push -q origin main
git log --oneline -1
