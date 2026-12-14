#!/usr/bin/env python3
"""Classify conversations from lmarena-ai/arena-human-preference-140k into topics.

Uses gpt-5-mini via the OpenAI Batch API. Cost is minimized through three levers:

  1. Batch API        - 50% cheaper than synchronous calls (24h completion window).
  2. Prompt caching   - the static 1_prompt.txt instructions are placed first (as the
                        system message, identical on every request) so the long prefix
                        is cached automatically (~90% cheaper on cache hits).
  3. Deduplication    - identical formatted conversations are classified once and the
                        label is fanned back out to every row that shares the text.

Output cost is bounded with reasoning_effort="minimal" and a small
max_completion_tokens, since topic labels are short.

Workflow (resumable, state-file driven):

    python comp_derived_crit/1_classify_topics.py prepare [--limit N] [--no-dedup]
    python comp_derived_crit/1_classify_topics.py submit
    python comp_derived_crit/1_classify_topics.py poll        # repeat until all batches complete
    python comp_derived_crit/1_classify_topics.py collect

Convenience:
    python comp_derived_crit/1_classify_topics.py run         # prepare + submit
    python comp_derived_crit/1_classify_topics.py finish      # poll-until-done + collect

Requires the OPENAI_API_KEY environment variable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from io_safety import guard_overwrite, guard_glob, archive_file, SCRIPT_DIR

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASET = "lmarena-ai/arena-human-preference-140k"
SPLIT = "train"
MODEL = "gpt-5-mini"
ENDPOINT = "/v1/chat/completions"
COMPLETION_WINDOW = "24h"

MAX_CHARS = 5000              # truncate each *message* to this length (per the paper)
# Following the paper, we classify the last user message using the prior N messages
# as context. Total turns kept = CONTEXT_MESSAGES + 1 (the target message itself).
CONTEXT_MESSAGES = 10
REASONING_EFFORT = "minimal"  # cheap reasoning for short classification labels
# gpt-5-mini is a reasoning model: reasoning tokens count against this budget, so
# keep headroom above the (short) label to avoid truncation -> empty/unlabeled rows.
# Billed output stays tiny since the prompt forces a single-category answer.
MAX_COMPLETION_TOKENS = 2000

# Batch API limits: <=50,000 requests AND <=200 MB per input file.
# 5000-char bodies + a repeated system prompt mean 50k lines can exceed 200 MB,
# so we split on whichever limit is hit first.
MAX_REQUESTS_PER_FILE = 50_000
MAX_BYTES_PER_FILE = 190 * 1024 * 1024  # 190 MB headroom under the 200 MB cap
# Accounts also cap *enqueued* batch tokens (e.g. 20M for gpt-5-mini). Each batch
# must fit under that, so we also split files by an estimated-token budget. The
# estimate is conservative (counts input + reserved output) so a batch never gets
# rejected. Override per-account with --max-batch-tokens.
MAX_BATCH_TOKENS = 18_000_000

WORK_DIR = SCRIPT_DIR / "1_input_output"
PROMPT_FILE = SCRIPT_DIR / "1_prompt.txt"  # Chatterji, A., Cunningham, T., Deming, 
# D. J., Hitzig, Z., Ong, C., Shan, C. Y., & Wadman, K. (2025). How people use 
# chatgpt (No. w34255). National Bureau of Economic Research.
STATE_FILE = WORK_DIR / "state.json"
MAPPING_FILE = WORK_DIR / "mapping.parquet"
RESULTS_PARQUET = WORK_DIR / "results.parquet"
RESULTS_CSV = WORK_DIR / "results.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_prompt() -> str:
    """Read the user-supplied classification prompt (system message)."""
    if not PROMPT_FILE.exists():
        sys.exit(
            f"ERROR: {PROMPT_FILE} not found. Create it with your classification "
            "instructions before running `prepare`."
        )
    text = PROMPT_FILE.read_text(encoding="utf-8").strip()
    if not text:
        sys.exit(f"ERROR: {PROMPT_FILE} is empty. Add your classification instructions.")
    return text


def parse_labels(prompt: str) -> set[str]:
    """Extract the valid label set from the prompt's **bolded** category tokens.

    Derived from 1_prompt.txt so validation stays in sync if the taxonomy is edited.
    """
    return set(re.findall(r"\*\*([a-z0-9_]+)\*\*", prompt))


def normalize_label(raw: str) -> str:
    """Normalize a model reply to a bare label for validation/matching."""
    s = (raw or "").strip().splitlines()[0] if (raw or "").strip() else ""
    s = s.strip().strip('"').strip("'").strip("`").strip().rstrip(".").lower()
    return s


def _content_to_str(content) -> str:
    """Coerce a turn's `content` (str, or list of parts) into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                # e.g. {"type": "text", "text": "..."}
                parts.append(str(part.get("text") or part.get("content") or ""))
            else:
                parts.append(str(part))
        return "".join(parts)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or content)
    return str(content)


def format_conversation(conv_a, context_messages: int = CONTEXT_MESSAGES,
                        max_chars: int = MAX_CHARS) -> str:
    """Format conversation_a as [user]: "..."\\n[assistant]: "...".

    Only the user and assistant turns from conversation_a are used (conversation_b
    is ignored). Following the paper:
      - each *message* is truncated to `max_chars` characters, and
      - only the last `context_messages` + 1 turns are kept (the target message plus
        that many preceding messages as context). `context_messages` < 0 keeps all.
    """
    turns = [t for t in (conv_a or []) if isinstance(t, dict) and t.get("role")]
    if context_messages is not None and context_messages >= 0:
        turns = turns[-(context_messages + 1):]
    lines = []
    for turn in turns:
        role = turn.get("role", "")
        content = _content_to_str(turn.get("content"))[:max_chars]
        lines.append(f'[{role}]: "{content}"')
    return "\n".join(lines)


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def build_request(custom_id: str, prompt: str, text: str) -> dict:
    """One JSONL line for the Batch API.

    The static prompt goes in the system message (cached prefix); the variable
    conversation goes last in the user message.
    """
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": ENDPOINT,
        "body": {
            "model": MODEL,
            "reasoning_effort": REASONING_EFFORT,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
        },
    }


def read_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"batches": []}


def write_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2))


def get_client():
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("ERROR: OPENAI_API_KEY environment variable is not set.")
    from openai import OpenAI
    return OpenAI()


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def cmd_prepare(args) -> None:
    import pandas as pd
    from datasets import load_dataset
    from tqdm import tqdm

    prompt = load_prompt()
    WORK_DIR.mkdir(exist_ok=True)

    # Never wipe by default: refuse if prior prepare outputs exist. With --force,
    # the user has explicitly consented to replacing the stale batch inputs.
    force = getattr(args, "force", False)
    stale = guard_glob(WORK_DIR, "batch_input_*.jsonl", force=force)
    guard_overwrite(MAPPING_FILE, force=force)
    for old in stale:
        old.unlink()

    print(f"Loading dataset {DATASET} (split={SPLIT})...")
    if getattr(args, "sample", None):
        # Random sample of N rows, reproducible via --seed.
        ds = load_dataset(DATASET, split=SPLIT)
        n = len(ds)
        k = min(args.sample, n)
        idx = sorted(random.Random(args.seed).sample(range(n), k))
        ds = ds.select(idx)
        rows_iter = ds
        total = len(ds)
        print(f"  random sample: {k:,} of {n:,} rows (seed {args.seed})")
    elif args.limit:
        # Streaming avoids downloading the full 1.6 GB for a small test run.
        ds = load_dataset(DATASET, split=SPLIT, streaming=True)
        rows_iter = (row for _, row in zip(range(args.limit), ds))
        total = args.limit
    else:
        ds = load_dataset(DATASET, split=SPLIT)
        rows_iter = ds
        total = len(ds)

    dedup = not args.no_dedup
    mapping_ids: list[str] = []      # row id
    mapping_hashes: list[str] = []   # text hash (custom_id)
    seen: dict[str, str] = {}        # hash -> text, for unique requests

    n_rows = 0
    for row in tqdm(rows_iter, total=total, desc="formatting"):
        n_rows += 1
        rid = str(row.get("id"))
        text = format_conversation(row.get("conversation_a"),
                                   context_messages=args.context_messages)
        h = text_hash(text)
        mapping_ids.append(rid)
        mapping_hashes.append(h)
        if dedup:
            if h not in seen:
                seen[h] = text
        else:
            seen[h] = text  # still dedup identical texts for the API, mapping fans out

    # Persist row id -> hash mapping for `collect` to fan labels back out.
    pd.DataFrame({"id": mapping_ids, "hash": mapping_hashes}).to_parquet(MAPPING_FILE)

    # Write unique requests, splitting by request-count, byte-size AND token budget.
    max_batch_tokens = getattr(args, "max_batch_tokens", MAX_BATCH_TOKENS)
    prompt_tokens = len(prompt) // 4  # rough, conservative token estimate
    file_idx = 0
    line_count = 0
    byte_count = 0
    token_count = 0
    fh = None

    def open_new_file():
        nonlocal fh, file_idx, line_count, byte_count, token_count
        if fh is not None:
            fh.close()
            file_idx += 1
        path = WORK_DIR / f"batch_input_{file_idx}.jsonl"
        fh = path.open("w", encoding="utf-8")
        line_count = 0
        byte_count = 0
        token_count = 0
        return path

    open_new_file()
    n_unique = 0
    for h, text in seen.items():
        n_unique += 1
        line = json.dumps(build_request(h, prompt, text), ensure_ascii=False) + "\n"
        encoded = len(line.encode("utf-8"))
        # Conservative enqueued-token estimate: input (prompt + content) + reserved
        # output, so a batch never exceeds the account's enqueued-token cap.
        est_tokens = prompt_tokens + len(text) // 4 + MAX_COMPLETION_TOKENS
        if (line_count >= MAX_REQUESTS_PER_FILE
                or (byte_count + encoded) > MAX_BYTES_PER_FILE
                or (token_count + est_tokens) > max_batch_tokens):
            open_new_file()
        fh.write(line)
        line_count += 1
        byte_count += encoded
        token_count += est_tokens
    if fh is not None:
        fh.close()

    n_files = file_idx + 1
    # Rough cost estimate (batch + cache discounts not modeled precisely).
    approx_input_tokens = n_unique * (len(prompt) + MAX_CHARS) / 4
    print()
    print(f"  rows processed        : {n_rows:,}")
    print(f"  unique conversations  : {n_unique:,}  (dedup {'on' if dedup else 'off'})")
    print(f"  batch input files     : {n_files}")
    print(f"  ~input tokens (1st run): {approx_input_tokens/1e6:.1f}M "
          f"(before caching; repeated prompt prefix is cached ~90% off)")
    print(f"  mapping written       : {MAPPING_FILE}")
    print()
    print(f"Inspect {WORK_DIR / 'batch_input_0.jsonl'}, then run: "
          "python comp_derived_crit/1_classify_topics.py submit")


# ---------------------------------------------------------------------------
# submit
# ---------------------------------------------------------------------------

def _is_enqueued_limit_error(exc) -> bool:
    msg = str(getattr(exc, "message", "") or exc).lower()
    return "enqueued" in msg and "token" in msg and "limit" in msg


def cmd_submit(args) -> None:
    if getattr(args, "file", None):
        files = [Path(f) for f in args.file]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            sys.exit("ERROR: file(s) not found: " + ", ".join(missing))
    else:
        files = sorted(WORK_DIR.glob("batch_input_*.jsonl"))
        if not files:
            sys.exit("ERROR: no batch_input_*.jsonl files found. Run `prepare` first.")
    client = get_client()

    interval = getattr(args, "interval", 120)
    # Explicitly naming files (--file) means "submit these" — resubmit even if
    # already recorded, replacing the prior batch entry for that filename.
    explicit = bool(getattr(args, "file", None))
    state = read_state()
    if getattr(args, "fresh", False):
        # Start a clean submission: archive the old state (e.g. after re-prepare,
        # where the recorded filenames now point at freshly regenerated content).
        bak = archive_file(STATE_FILE)
        if bak:
            print(f"--fresh: archived previous submit state -> {bak}")
        state = {"batches": []}

    for path in files:
        prior = next((b for b in state["batches"] if b["file"] == path.name), None)
        if prior and not explicit:
            print(f"skip (already submitted): {path.name}")
            continue
        if prior:  # explicit resubmit: drop the old record, track the new batch
            print(f"resubmitting {path.name} (replaces prior batch {prior['batch_id']}, "
                  f"status {prior.get('status')})")
            state["batches"] = [b for b in state["batches"] if b is not prior]
            write_state(state)
        print(f"uploading {path.name} ...")
        up = client.files.create(file=path.open("rb"), purpose="batch")
        # Throttle on the account's enqueued-token cap: if the queue is full, wait
        # for in-progress batches to drain, then retry this same upload.
        while True:
            try:
                batch = client.batches.create(
                    input_file_id=up.id,
                    endpoint=ENDPOINT,
                    completion_window=COMPLETION_WINDOW,
                )
                break
            except Exception as e:  # noqa: BLE001 - inspect message, re-raise others
                if not _is_enqueued_limit_error(e):
                    raise
                print(f"  enqueued-token limit reached; waiting {interval}s for "
                      "in-progress batches to drain, then retrying...")
                _refresh_statuses(client, state)  # refresh + show progress
                for b in state["batches"]:
                    print(f"    {b['file']}: {b['status']}")
                time.sleep(interval)
        state["batches"].append({
            "file": path.name,
            "file_id": up.id,
            "batch_id": batch.id,
            "status": batch.status,
        })
        write_state(state)
        print(f"  -> batch {batch.id} ({batch.status})")

    print(f"\nSubmitted {len(state['batches'])} batch(es). "
          "Run: python comp_derived_crit/1_classify_topics.py poll")


# ---------------------------------------------------------------------------
# poll
# ---------------------------------------------------------------------------

def _refresh_statuses(client, state) -> dict:
    for b in state["batches"]:
        batch = client.batches.retrieve(b["batch_id"])
        b["status"] = batch.status
        b["output_file_id"] = getattr(batch, "output_file_id", None)
        b["error_file_id"] = getattr(batch, "error_file_id", None)
        counts = getattr(batch, "request_counts", None)
        if counts is not None:
            b["counts"] = {
                "completed": getattr(counts, "completed", None),
                "failed": getattr(counts, "failed", None),
                "total": getattr(counts, "total", None),
            }
    write_state(state)
    return state


def cmd_poll(args) -> None:
    client = get_client()
    state = read_state()
    if not state["batches"]:
        sys.exit("ERROR: no batches in state.json. Run `submit` first.")
    state = _refresh_statuses(client, state)

    done_states = {"completed", "failed", "expired", "cancelled"}
    all_done = True
    for b in state["batches"]:
        counts = b.get("counts") or {}
        c = counts.get("completed")
        t = counts.get("total")
        progress = f" [{c}/{t}]" if c is not None and t else ""
        print(f"  {b['file']}: {b['status']}{progress}")
        if b["status"] not in done_states:
            all_done = False

    if all_done:
        print("\nAll batches finished. Run: python comp_derived_crit/1_classify_topics.py collect")
        sys.exit(0)
    else:
        print("\nStill processing. Re-run `poll` later (batches complete within 24h).")
        sys.exit(1)


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------

def _parse_topic(line_obj):
    """Return (custom_id, topic_or_None, finish_reason) from one batch output line."""
    cid = line_obj.get("custom_id")
    resp = line_obj.get("response") or {}
    body = resp.get("body") or {}
    finish = None
    try:
        choice = body["choices"][0]
        finish = choice.get("finish_reason")
        topic = (choice["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError):
        topic = None
    return cid, topic, finish


def cmd_collect(args) -> None:
    import pandas as pd

    client = get_client()
    state = read_state()
    state = _refresh_statuses(client, state)

    hash_to_topic: dict[str, str] = {}
    raw_by_hash: dict[str, str] = {}
    failures: list[dict] = []  # {custom_id, reason} for empty/errored requests
    n_failed = 0

    for b in state["batches"]:
        if b["status"] != "completed":
            print(f"WARNING: {b['file']} status={b['status']} - skipping.")
            continue
        out_id = b.get("output_file_id")
        if out_id:
            content = client.files.content(out_id).text
            out_path = WORK_DIR / f"batch_output_{b['file']}"
            out_path.write_text(content, encoding="utf-8")
            for line in content.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                cid, topic, finish = _parse_topic(obj)
                if cid is None:
                    continue
                if topic:
                    hash_to_topic[cid] = topic
                    raw_by_hash[cid] = topic
                else:
                    n_failed += 1
                    failures.append({"custom_id": cid,
                                     "reason": f"empty_response (finish={finish})"})
        err_id = b.get("error_file_id")
        if err_id:
            err_text = client.files.content(err_id).text
            (WORK_DIR / f"batch_errors_{b['file']}").write_text(err_text, encoding="utf-8")
            for l in err_text.splitlines():
                if not l.strip():
                    continue
                eo = json.loads(l)
                msg = ((eo.get("response") or {}).get("body") or {}).get("error") \
                    or eo.get("error") or "error"
                failures.append({"custom_id": eo.get("custom_id"),
                                 "reason": f"error: {str(msg)[:200]}"})
                n_failed += 1
            print(f"NOTE: {b['file']} had errored request(s); "
                  f"see {WORK_DIR / ('batch_errors_' + b['file'])}")

    if not MAPPING_FILE.exists():
        sys.exit("ERROR: mapping.parquet missing. Re-run `prepare`.")

    # Validate replies against the label set derived from 1_prompt.txt (if present).
    valid_labels = parse_labels(PROMPT_FILE.read_text(encoding="utf-8")) \
        if PROMPT_FILE.exists() else set()
    if not valid_labels:
        print("NOTE: could not derive labels from 1_prompt.txt; skipping validation.")

    # `topic` = normalized label; `raw_response` keeps the model's exact reply.
    hash_to_norm = {h: normalize_label(r) for h, r in hash_to_topic.items()}

    mapping = pd.read_parquet(MAPPING_FILE)
    mapping["topic"] = mapping["hash"].map(hash_to_norm)
    mapping["raw_response"] = mapping["hash"].map(raw_by_hash)
    labeled = mapping["topic"].notna()
    if valid_labels:
        mapping["valid"] = labeled & mapping["topic"].isin(valid_labels)
    else:
        mapping["valid"] = labeled

    n_total = len(mapping)
    n_labeled = int(labeled.sum())
    n_unlabeled = n_total - n_labeled
    n_invalid = int((labeled & ~mapping["valid"]).sum())

    failed_csv = WORK_DIR / "failed_requests.csv"
    guard_overwrite(RESULTS_PARQUET, RESULTS_CSV, WORK_DIR / "invalid_labels.csv",
                    failed_csv, force=getattr(args, "force", False))
    out = mapping[["id", "topic", "valid", "raw_response"]]
    out.to_parquet(RESULTS_PARQUET)
    out.to_csv(RESULTS_CSV, index=False)

    # Surface out-of-taxonomy replies so they aren't silently accepted.
    if n_invalid:
        bad = mapping.loc[labeled & ~mapping["valid"], ["id", "topic", "raw_response"]]
        bad.drop_duplicates("raw_response").to_csv(WORK_DIR / "invalid_labels.csv",
                                                   index=False)

    # Write the failed/empty/errored requests (id, custom_id, reason) so they're
    # traceable and easy to resubmit.
    if failures:
        hash_to_id = dict(zip(mapping["hash"], mapping["id"]))
        pd.DataFrame([{"id": hash_to_id.get(f["custom_id"]),
                       "custom_id": f["custom_id"], "reason": f["reason"]}
                      for f in failures]).to_csv(failed_csv, index=False)

    print()
    print(f"  rows total          : {n_total:,}")
    print(f"  rows labeled        : {n_labeled:,}")
    print(f"  rows unlabeled      : {n_unlabeled:,}")
    print(f"  out-of-taxonomy     : {n_invalid:,}"
          + (f" (see {WORK_DIR / 'invalid_labels.csv'})" if n_invalid else ""))
    print(f"  failed requests     : {n_failed:,}"
          + (f" (see {failed_csv})" if failures else ""))
    print(f"  unique valid topics : "
          f"{out.loc[out['valid'], 'topic'].nunique():,} / {len(valid_labels) or '?'}")
    print(f"\n  results -> {RESULTS_CSV} and {RESULTS_PARQUET}")


# ---------------------------------------------------------------------------
# convenience wrappers
# ---------------------------------------------------------------------------

def cmd_run(args) -> None:
    cmd_prepare(args)
    cmd_submit(args)


def cmd_finish(args) -> None:
    client = get_client()
    while True:
        state = _refresh_statuses(client, read_state())
        done_states = {"completed", "failed", "expired", "cancelled"}
        pending = [b for b in state["batches"] if b["status"] not in done_states]
        for b in state["batches"]:
            print(f"  {b['file']}: {b['status']}")
        if not pending:
            break
        print(f"  {len(pending)} batch(es) still processing; sleeping {args.interval}s...\n")
        time.sleep(args.interval)
    cmd_collect(args)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _apply_work_dir(work_dir: Path) -> None:
    """Point all output paths at `work_dir` (default 'work'). All commands read
    these module globals, so every artifact for a run lives under one directory."""
    global WORK_DIR, STATE_FILE, MAPPING_FILE, RESULTS_PARQUET, RESULTS_CSV
    WORK_DIR = work_dir
    STATE_FILE = WORK_DIR / "state.json"
    MAPPING_FILE = WORK_DIR / "mapping.parquet"
    RESULTS_PARQUET = WORK_DIR / "results.parquet"
    RESULTS_CSV = WORK_DIR / "results.csv"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    # Shared across all subcommands: where this run's files live.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--work-dir", type=Path, default=WORK_DIR,
                        help=f"directory for this run's files (default {WORK_DIR})")

    sp = sub.add_parser("prepare", parents=[common], help="build batch input JSONL files")
    sp.add_argument("--limit", type=int, default=None,
                    help="only process the first N rows (test runs)")
    sp.add_argument("--sample", type=int, default=None,
                    help="randomly sample N rows from the full dataset (reproducible "
                         "via --seed); takes precedence over --limit")
    sp.add_argument("--seed", type=int, default=67,
                    help="random seed for --sample (default 67)")
    sp.add_argument("--no-dedup", action="store_true",
                    help="disable deduplication of identical conversations")
    sp.add_argument("--context-messages", type=int, default=CONTEXT_MESSAGES,
                    help=f"prior messages kept as context, target message included "
                         f"(default {CONTEXT_MESSAGES}; -1 = keep all turns)")
    sp.add_argument("--force", action="store_true",
                    help="explicitly replace existing outputs (off by default)")
    sp.add_argument("--max-batch-tokens", type=int, default=MAX_BATCH_TOKENS,
                    help=f"per-batch enqueued-token budget (default {MAX_BATCH_TOKENS:,}; "
                         "keep under your account's enqueued-token cap)")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("submit", parents=[common], help="upload files and create batches")
    sp.add_argument("--file", nargs="+", type=Path, default=None,
                    help="submit only these specific .jsonl file(s) instead of every "
                         "batch_input_*.jsonl in the work dir")
    sp.add_argument("--interval", type=int, default=120,
                    help="seconds to wait between retries when the enqueued-token "
                         "cap is hit (default 120)")
    sp.add_argument("--fresh", action="store_true",
                    help="archive any prior state.json and submit all current files "
                         "as a clean run (use after re-prepare; nothing is skipped)")
    sp.set_defaults(func=cmd_submit)

    sp = sub.add_parser("poll", parents=[common],
                        help="check batch status (exit 0 when all done)")
    sp.set_defaults(func=cmd_poll)

    sp = sub.add_parser("collect", parents=[common],
                        help="download results and write results.csv/parquet")
    sp.add_argument("--force", action="store_true",
                    help="explicitly replace existing results files (off by default)")
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("run", parents=[common], help="prepare + submit")
    sp.add_argument("--limit", type=int, default=None)
    sp.add_argument("--sample", type=int, default=None)
    sp.add_argument("--seed", type=int, default=67)
    sp.add_argument("--no-dedup", action="store_true")
    sp.add_argument("--context-messages", type=int, default=CONTEXT_MESSAGES)
    sp.add_argument("--force", action="store_true",
                    help="explicitly replace existing outputs (off by default)")
    sp.add_argument("--max-batch-tokens", type=int, default=MAX_BATCH_TOKENS)
    sp.add_argument("--interval", type=int, default=120)
    sp.add_argument("--fresh", action="store_true",
                    help="archive any prior state.json and submit as a clean run")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("finish", parents=[common], help="poll until done, then collect")
    sp.add_argument("--interval", type=int, default=300,
                    help="seconds between status checks (default 300)")
    sp.set_defaults(func=cmd_finish)

    args = p.parse_args()
    _apply_work_dir(args.work_dir)
    args.func(args)


if __name__ == "__main__":
    main()
