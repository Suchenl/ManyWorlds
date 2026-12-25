#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
python scripts/render_gradient_canary.py --gradcheck --strict "$@"
