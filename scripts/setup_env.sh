#!/usr/bin/env bash
#
# scripts/setup_env.sh
# ====================
#
# WHAT THIS DOES (plain language)
#     Rebuilds this project's Python environment from scratch on a clean
#     machine. It creates an isolated folder (.venv) holding its own copy of
#     Python plus every library the project needs, at the versions pinned in
#     requirements.txt, then runs the GPU check to confirm the result works.
#
# WHAT IT EXPECTS AS INPUT
#     - Python 3.12 available as `python3.12` (on macOS: `brew install python@3.12`)
#     - requirements.txt in the project root
#     - Internet access to PyPI
#     - Roughly 3 GB of free disk space
#
# WHAT IT PRODUCES
#     - .venv/ in the project root (gitignored)
#     - A results JSON in results/ from the GPU verification run
#     - Exit code 0 if the environment builds AND the GPU check passes
#
# HOW LONG IT TAKES
#     2-5 minutes on a warm connection, most of it downloading PyTorch.
#
# USAGE
#     bash scripts/setup_env.sh

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PY=python3.12

echo "==> Project root: $PROJECT_ROOT"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "ERROR: $PY not found. On macOS: brew install python@3.12" >&2
  exit 1
fi

echo "==> Creating virtual environment (.venv) with $($PY --version)"
rm -rf .venv
"$PY" -m venv .venv

# uv is a much faster drop-in for pip. Fall back to pip if it is absent --
# the resulting environment is identical either way.
echo "==> Installing pinned dependencies from requirements.txt"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python .venv/bin/python -r requirements.txt
else
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

echo "==> Recording the exact resolved versions to requirements.lock.txt"
.venv/bin/python -m pip freeze > requirements.lock.txt

echo "==> Verifying the GPU"
.venv/bin/python scripts/verify_gpu.py

echo
echo "==> Done. Activate with:  source .venv/bin/activate"
echo "    Or invoke directly:   .venv/bin/python scripts/<name>.py"
