"""
config/provenance.py
====================

WHAT THIS DOES (plain language)
    Answers the question "exactly what code produced this result?" so that any
    number in results/ can be traced back to the source that generated it.

    The usual way to do this is to record a git commit hash. This project is
    NOT a git repository, so instead we fingerprint the source files directly:
    we read every .py file in config/ and scripts/, hash their contents, and
    combine those into one short ID. If two runs share a fingerprint, they ran
    identical code. If they differ, the code changed between them.

    A content hash is in some ways stronger than a commit hash: a commit hash
    only tells you what was *committed*, and quietly lies if you edited a file
    and forgot to commit. A content hash cannot lie -- it reflects the bytes
    that were actually on disk when the script ran.

    If a git repository is ever added later, this module picks that up too and
    records both, with no changes needed at any call site.

WHAT IT EXPECTS AS INPUT
    Nothing. It reads the project's own source files.

WHAT IT PRODUCES
    get_provenance() -> a dict, ready to drop into a results JSON:
        code_fingerprint  short combined hash of all source files
        code_files        per-file {relative path: individual hash}
        n_code_files      how many files went into the fingerprint
        git_commit        commit hash, or None if this is not a git repo
        git_dirty         uncommitted changes present, or None if no repo
        environment_lock  hash of requirements.lock.txt, or None

HOW LONG IT TAKES
    Milliseconds. It hashes a handful of small text files.

USAGE
    from config.provenance import get_provenance
    record = {"provenance": get_provenance(), ...}
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Directories whose .py files define "the code that produced a result".
#: Add to this list if the project grows new source directories.
SOURCE_DIRS = ("config", "scripts")


def _sha256_file(path: Path) -> str:
    """Hash one file's exact bytes."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _git(*args: str) -> Optional[str]:
    """Run a git command, returning None if git or the repo is unavailable."""
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def get_provenance() -> Dict[str, Any]:
    """Return a dict identifying exactly which code produced a result."""
    # --- Per-file content hashes -----------------------------------------
    files: Dict[str, str] = {}
    for d in SOURCE_DIRS:
        directory = PROJECT_ROOT / d
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            files[str(path.relative_to(PROJECT_ROOT))] = _sha256_file(path)

    # --- One combined fingerprint over all of them ------------------------
    # Sorted so the result does not depend on filesystem ordering.
    combined = hashlib.sha256()
    for rel in sorted(files):
        combined.update(rel.encode())
        combined.update(files[rel].encode())
    fingerprint = combined.hexdigest()[:16]

    # --- Environment lock -------------------------------------------------
    lock = PROJECT_ROOT / "requirements.lock.txt"
    env_hash = _sha256_file(lock)[:16] if lock.is_file() else None

    # --- Git, if it happens to exist --------------------------------------
    is_repo = (PROJECT_ROOT / ".git").exists()
    commit = _git("rev-parse", "HEAD") if is_repo else None
    dirty_out = _git("status", "--porcelain") if is_repo else None

    return {
        "code_fingerprint": fingerprint,
        "code_files": files,
        "n_code_files": len(files),
        "environment_lock_hash": env_hash,
        "is_git_repo": is_repo,
        "git_commit": commit,
        "git_dirty": bool(dirty_out) if dirty_out is not None else None,
    }


if __name__ == "__main__":
    import json

    p = get_provenance()
    print(f"code fingerprint : {p['code_fingerprint']}  "
          f"({p['n_code_files']} source files)")
    print(f"environment lock : {p['environment_lock_hash']}")
    print(f"git repo         : {p['is_git_repo']}")
    print()
    print(json.dumps(p["code_files"], indent=2))
