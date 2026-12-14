#!/usr/bin/env python3
"""
build_retry_batch.py

Collect every errored request from a run's `batch_errors_*.jsonl` (and optionally
the empty completions in `batch_output_*.jsonl`) and write their ORIGINAL request
bodies to new `retry_input_*.jsonl` files, so the failures can be resubmitted.

The retry requests keep their original `custom_id`s, so after resubmitting and
`collect`, results map straight back via `mapping.parquet` and fill the failed
rows. Output files use a `retry_input_` prefix (not `batch_input_`) so they don't
collide with the originals in `state.json` and aren't picked up by a plain
`submit` glob — submit them explicitly with `--file`.

Usage:
    python comp_derived_crit/build_retry_batch.py [--work-dir comp_derived_crit/2_input_output/gpt-5] [--include-empty]
        [--max-completion-tokens N] [--max-batch-tokens N] [--force]

Then, e.g.:
    python comp_derived_crit/2_preference_explanations.py submit --file comp_derived_crit/2_input_output/gpt-5/retry_input_0.jsonl
    python comp_derived_crit/2_preference_explanations.py poll
    python comp_derived_crit/2_preference_explanations.py collect --force
"""

import argparse
import collections
import json
import sys
from pathlib import Path

from io_safety import guard_glob, SCRIPT_DIR

DEFAULT_MAX_BATCH_TOKENS = 2_500_000   # safe under gpt-5's 3M enqueued cap
MAX_REQUESTS_PER_FILE = 50_000


def _content_len(messages) -> int:
    total = 0
    for m in messages or []:
        c = m.get("content")
        total += len(c) if isinstance(c, str) else len(str(c))
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, default=SCRIPT_DIR / "2_input_output" / "gpt-5",
                    help="run directory holding batch_errors_*/batch_output_*/batch_input_*")
    ap.add_argument("--include-empty", action="store_true",
                    help="also retry completed-but-empty responses (e.g. finish=length)")
    ap.add_argument("--max-completion-tokens", type=int, default=None,
                    help="override max_completion_tokens in retry bodies (helps the "
                         "'max_tokens reached' failures actually succeed)")
    ap.add_argument("--max-batch-tokens", type=int, default=DEFAULT_MAX_BATCH_TOKENS,
                    help=f"per-file enqueued-token budget (default {DEFAULT_MAX_BATCH_TOKENS:,})")
    ap.add_argument("--force", action="store_true",
                    help="replace existing retry_input_*.jsonl (off by default)")
    args = ap.parse_args()

    wd = args.work_dir
    if not wd.exists():
        sys.exit(f"ERROR: {wd} not found.")

    # 1. Errored custom_ids (and reasons, for reporting) from batch_errors_*.
    errored, reasons = set(), collections.Counter()
    for f in sorted(wd.glob("batch_errors_*.jsonl")):
        for line in f.open():
            if not line.strip():
                continue
            o = json.loads(line)
            cid = o.get("custom_id")
            if cid is None:
                continue
            errored.add(cid)
            err = (o.get("response") or {}).get("body", {}).get("error") or o.get("error") or {}
            code = (err.get("code") or err.get("type")) if isinstance(err, dict) else str(err)
            reasons[code] += 1

    # 1b. Optionally include empty completions from batch_output_*.
    empty = set()
    if args.include_empty:
        for f in sorted(wd.glob("batch_output_*.jsonl")):
            for line in f.open():
                if not line.strip():
                    continue
                o = json.loads(line)
                body = (o.get("response") or {}).get("body") or {}
                try:
                    content = body["choices"][0]["message"]["content"] or ""
                except (KeyError, IndexError, TypeError):
                    content = ""
                if not content.strip():
                    empty.add(o.get("custom_id"))

    targets = (errored | empty) - {None}
    print(f"errored (batch_errors_*): {len(errored)}  {dict(reasons)}")
    if args.include_empty:
        print(f"empty completions       : {len(empty)}")
    print(f"unique requests to retry : {len(targets)}")
    if not targets:
        sys.exit("Nothing to retry.")

    # 2. Map custom_id -> original request object (from batch_input_*, NOT retry_*).
    id2req = {}
    for f in sorted(wd.glob("batch_input_*.jsonl")):
        for line in f.open():
            if not line.strip():
                continue
            o = json.loads(line)
            id2req[o.get("custom_id")] = o
    missing = sorted(c for c in targets if c not in id2req)
    if missing:
        print(f"WARNING: {len(missing)} errored custom_id(s) not found in "
              f"batch_input_* and will be skipped (e.g. {missing[:3]})")

    # 3. Write retry files, split by request-count and token budget.
    existing = guard_glob(wd, "retry_input_*.jsonl", force=args.force)
    for old in existing:  # only reached when --force
        old.unlink()

    file_idx = line_count = token_count = 0
    fh = None

    def open_new_file():
        nonlocal fh, file_idx, line_count, token_count
        if fh is not None:
            fh.close()
            file_idx += 1
        fh = (wd / f"retry_input_{file_idx}.jsonl").open("w", encoding="utf-8")
        line_count = token_count = 0

    open_new_file()
    n_written = 0
    for cid in sorted(targets):
        req = id2req.get(cid)
        if req is None:
            continue
        body = req.get("body", {})
        if args.max_completion_tokens:
            body["max_completion_tokens"] = args.max_completion_tokens
        est = _content_len(body.get("messages")) // 4 + body.get("max_completion_tokens", 4000)
        line = json.dumps(req, ensure_ascii=False) + "\n"
        if line_count and (line_count >= MAX_REQUESTS_PER_FILE
                           or token_count + est > args.max_batch_tokens):
            open_new_file()
        fh.write(line)
        line_count += 1
        token_count += est
        n_written += 1
    if fh is not None:
        fh.close()

    n_files = file_idx + 1
    print(f"\nwrote {n_written} request(s) to {n_files} file(s): "
          f"{wd}/retry_input_0.jsonl ..")
    print("resubmit with, e.g.:")
    files = " ".join(f"{wd}/retry_input_{i}.jsonl" for i in range(n_files))
    print(f"  python comp_derived_crit/2_preference_explanations.py submit --file {files}")


if __name__ == "__main__":
    main()
