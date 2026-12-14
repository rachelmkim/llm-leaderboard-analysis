"""Safety helpers so the pipeline never deletes or silently overwrites data.

Policy: nothing is ever removed or overwritten by default. A script will refuse
to clobber an existing file and exit with a clear message; the user must move the
file aside or pass an explicit `--force` to replace it.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Directory this file lives in (i.e. comp_derived_crit/), so the pipeline's
# input/output paths resolve correctly regardless of the caller's cwd.
SCRIPT_DIR = Path(__file__).resolve().parent


def guard_overwrite(*paths, force: bool = False) -> None:
    """Exit unless every path is safe to write.

    If any path already exists and `force` is False, print which files would be
    clobbered and exit (non-zero) without touching anything.
    """
    existing = [str(Path(p)) for p in paths if p is not None and Path(p).exists()]
    if existing and not force:
        listing = "\n  ".join(existing)
        sys.exit(
            "ERROR: refusing to overwrite existing file(s) — nothing is wiped by "
            "default:\n  " + listing +
            "\n\nMove them aside, pick a different output path, or pass --force to "
            "explicitly replace them."
        )


def archive_file(path):
    """Rename an existing file aside to a non-clobbering '<name>.superseded[N]'.

    Used when a step (e.g. a fresh `prepare`) invalidates an earlier file but we
    must never delete data. Returns the backup path, or None if nothing existed.
    """
    p = Path(path)
    if not p.exists():
        return None
    i = 0
    while True:
        suffix = ".superseded" if i == 0 else f".superseded{i}"
        bak = p.with_name(p.name + suffix)
        if not bak.exists():
            break
        i += 1
    p.rename(bak)
    return bak


def guard_glob(directory, pattern: str, force: bool = False):
    """Guard a set of files matched by `pattern` in `directory`.

    Returns the matched paths. With `force=True` the caller may replace them;
    without it, exits if any exist (so a re-run never silently clobbers).
    """
    matches = sorted(Path(directory).glob(pattern))
    if matches and not force:
        listing = "\n  ".join(str(m) for m in matches)
        sys.exit(
            f"ERROR: {directory}/{pattern} already exists — refusing to overwrite "
            "(nothing is wiped by default):\n  " + listing +
            "\n\nUse a clean directory or pass --force to replace these files."
        )
    return matches
