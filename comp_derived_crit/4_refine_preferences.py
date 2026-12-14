#!/usr/bin/env python3
"""
4_refine_preferences.py

Normalizes / de-duplicates the flat preference list from 3_transform_preferences.py.
Preferences are grouped by their conversation's classified topic (the three target
topics, i.e. "use cases"); only the high-level preference (before " > ") is used,
deduped, and fed to a model in chunks of at most 250 to map each to a normalized
umbrella preference.

Pipeline position:
    2_preference_explanations.py -> 3_transform_preferences.py -> 4_refine_preferences.py

Two modes:
  - sync : call the API synchronously, chunk by chunk (quick, immediate).
  - batch: prepare -> submit -> poll -> collect, with ONE batch per use case.

--model is required (no default) on every subcommand and picks the model: any
OpenAI chat-completions model (e.g. gpt-5), any Gemini model (e.g.
gemini-3.6-flash; requires GEMINI_API_KEY/GOOGLE_API_KEY), or any Claude model
(e.g. claude-sonnet-5; requires ANTHROPIC_API_KEY). It also picks the default
input/output paths:

Input  : 3_input_output/<model>/preferences_flat.csv  (id, turn, model, preference)
Topics : 1_input_output/results.parquet | results.csv  (id -> topic, from 1_classify_topics.py)
Output : 4_input_output/<model>/normalized_preferences.csv (topic, chunk_index,
         finish_reason, normalized_preferences = the model's raw JSON list)
(batch-processing intermediates - batch_*.jsonl, state.json, batch_output_* -
also live directly in 4_input_output/<model>/.)

Usage:
    python comp_derived_crit/4_refine_preferences.py sync   --model M [--input P] [--output P] [--chunk-size N]
                                        [--no-dedup] [--dry-run] [--results-dir D] [--force]
    python comp_derived_crit/4_refine_preferences.py prepare --model M [--input P] [--chunk-size N] [--no-dedup]
                                        [--results-dir D] [--batch-dir D] [--force]
    python comp_derived_crit/4_refine_preferences.py submit  --model M [--batch-dir D] [--file F ...] [--fresh] [--interval S]
    python comp_derived_crit/4_refine_preferences.py poll    --model M [--batch-dir D]
    python comp_derived_crit/4_refine_preferences.py collect --model M [--batch-dir D] [--output P] [--force]

Requires OPENAI_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY), or ANTHROPIC_API_KEY
depending on --model (env var or .env).
"""

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

tp = importlib.import_module("3_transform_preferences")  # reuse the robust JSON-list parser
from io_safety import guard_overwrite, guard_glob, archive_file, SCRIPT_DIR

# Kept for smoke_test.py's direct call to call_model()/build_user_prompt(); the
# CLI itself no longer reads MODEL, it requires --model on every subcommand.
MODEL = "gpt-5"                 # reasoning model: reasoning_effort, no temperature
REASONING_EFFORT = "low"
MAX_COMPLETION_TOKENS = 32000   # up to ~250 short JSON objects + reasoning headroom
CHUNK_SIZE = 250                # max preferences fed to the model at once
ENDPOINT = "/v1/chat/completions"
COMPLETION_WINDOW = "24h"
MAX_BATCH_TOKENS = 2_500_000    # safe under gpt-5's 3M enqueued cap

DEFAULT_RESULTS_DIR = SCRIPT_DIR / "1_input_output"
TARGET_TOPICS = [
    "specific_info",
    "edit_or_critique_provided_text",
    "relationships_and_personal_reflection",
]

# Source: Vodrahalli, K., Wei, W., & Zou, J. (2025). Learning a Canonical 
# Basis of Human Preferences from Binary Ratings. arXiv preprint 
# arXiv:2503.24150.
SYSTEM_PROMPT = """I have a list of preferences, many of which are quite similar. I want to remove the redundant preferences, and group similar preferences under the same umbrella preference. Be consistent. Please output a JSON list where each element has the following format: {"preference": <original_preference>, "normalized_preference": <normalized_preference_that_removes_topic_specifics>} If the preference is really a combination of multiple preferences, instead use the following JSON format: {"preference": <original_preference>, "error": <very_short_description_of_issue>} Preceed the JSON dist with "```json" and postceded it with "```". Some examples:
    1. brevity --> concise
    2. context clarity --> clarity
    3. clarity --> clarity
    4. actionable feedback --> actionability
    5. adherence to user request --> follows instructions
"""


def provider_for(model: str) -> str:
    """Which API a model name routes to: gemini-* -> Gemini, claude-* -> Anthropic,
    else OpenAI."""
    if model.startswith("gemini"):
        return "gemini"
    if model.startswith("claude"):
        return "anthropic"
    return "openai"


def default_input(model: str) -> Path:
    return SCRIPT_DIR / "3_input_output" / model / "preferences_flat.csv"


def default_batch_dir(model: str) -> Path:
    return SCRIPT_DIR / "4_input_output" / model


def default_output(model: str) -> Path:
    return default_batch_dir(model) / "normalized_preferences.csv"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def get_client():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("ERROR: OPENAI_API_KEY not set (env var or .env file).")
    from openai import OpenAI
    return OpenAI()


def get_gemini_client():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("ERROR: GEMINI_API_KEY (or GOOGLE_API_KEY) not set (env var or .env file).")
    from google import genai
    return genai.Client()


def get_anthropic_client():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ERROR: ANTHROPIC_API_KEY not set (env var or .env file).")
    from anthropic import Anthropic
    return Anthropic()


def get_client_for(model: str):
    provider = provider_for(model)
    if provider == "gemini":
        return get_gemini_client()
    if provider == "anthropic":
        return get_anthropic_client()
    return get_client()


def load_classifier_results(results_dir):
    import pandas as pd
    parquet, csv = results_dir / "results.parquet", results_dir / "results.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv)
    sys.exit(f"ERROR: neither {parquet} nor {csv} found. Run 1_classify_topics.py "
             "first, or pass --results-dir to point at the directory with results.*.")


def build_user_prompt(preferences) -> str:
    """Numbered 'LIST OF PREFERENCE' block for one chunk."""
    lines = ["LIST OF PREFERENCE:"]
    for j, pref in enumerate(preferences, start=1):
        lines.append(f"{j}. {pref}")
    return "\n".join(lines) + "\n"


def build_body(user_prompt: str) -> dict:
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "reasoning_effort": REASONING_EFFORT,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
    }


def build_request(custom_id: str, model: str, user_prompt: str) -> dict:
    """Build one request in the batch-JSONL shape the target platform expects
    (CLI path only; parameterized by --model, unlike the smoke-test-only build_body)."""
    provider = provider_for(model)
    if provider == "gemini":
        request = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "generation_config": {"temperature": 0,
                                  "max_output_tokens": MAX_COMPLETION_TOKENS},
        }
        return {"key": custom_id, "request": request}
    if provider == "anthropic":
        # `temperature` is deprecated/rejected for current Claude models (e.g.
        # claude-sonnet-5) - omit it, matching gpt-5*'s reasoning-model handling below.
        params = {
            "model": model,
            "max_tokens": MAX_COMPLETION_TOKENS,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        return {"custom_id": custom_id, "params": params}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
    }
    # gpt-5* are reasoning models: they accept reasoning_effort and reject temperature.
    if model.startswith("gpt-5"):
        body["reasoning_effort"] = REASONING_EFFORT
    else:
        body["temperature"] = 0
    return {"custom_id": custom_id, "method": "POST", "url": ENDPOINT, "body": body}


def chunks_by_topic(args):
    """Return {topic: [chunk, ...]} of unique high-level preferences per use case."""
    import pandas as pd
    if not args.input.exists():
        sys.exit(f"ERROR: {args.input} not found. Run 3_transform_preferences.py first.")
    prefs = pd.read_csv(args.input)
    if "preference" not in prefs.columns or "id" not in prefs.columns:
        sys.exit("ERROR: input must have 'id' and 'preference' columns.")
    topics = load_classifier_results(args.results_dir)[["id", "topic"]].astype({"id": str})
    prefs["id"] = prefs["id"].astype(str)
    prefs = prefs.merge(topics, on="id", how="left")

    out = {}
    for topic in TARGET_TOPICS:
        sub = prefs[prefs["topic"] == topic]
        # High-level preference only (drop the " > detail" suffix).
        values = (sub["preference"].dropna().astype(str)
                  .map(lambda p: p.split(" > ", 1)[0].strip()))
        values = values[values != ""]
        if not args.no_dedup:
            values = values.drop_duplicates()
        pref_list = values.tolist()
        chunks = [pref_list[i:i + args.chunk_size]
                  for i in range(0, len(pref_list), args.chunk_size)]
        out[topic] = chunks
        print(f"topic={topic}: {len(sub)} rows -> {len(pref_list)} "
              f"{'unique ' if not args.no_dedup else ''}high-level preferences "
              f"-> {len(chunks)} chunk(s)")
    return out


# ---------------------------------------------------------------------------
# sync
# ---------------------------------------------------------------------------

def call_model(client, user_prompt):
    """Synchronous call with one retry. Returns (text_or_None, finish_reason).

    Kept exactly as-is (always OpenAI/MODEL) for smoke_test.py's direct use;
    the CLI uses call_model_openai/_gemini/_anthropic instead (see below)."""
    import openai
    for attempt in range(2):
        try:
            completion = client.chat.completions.create(**build_body(user_prompt))
            choice = completion.choices[0]
            return (choice.message.content or ""), choice.finish_reason
        except openai.APIError as e:
            if attempt == 0:
                print(f"  API error, retrying after 60s: {e}", file=sys.stderr)
                time.sleep(60)
            else:
                print(f"  API error on retry, skipping chunk: {e}", file=sys.stderr)
                return None, "error"


def call_model_openai(client, model, user_prompt):
    """Synchronous OpenAI call with one retry. Returns (text_or_None, finish_reason)."""
    import openai
    body = build_request("sync", model, user_prompt)["body"]
    for attempt in range(2):
        try:
            completion = client.chat.completions.create(**body)
            choice = completion.choices[0]
            return (choice.message.content or ""), choice.finish_reason
        except openai.APIError as e:
            if attempt == 0:
                print(f"  API error, retrying after 60s: {e}", file=sys.stderr)
                time.sleep(60)
            else:
                print(f"  API error on retry, skipping chunk: {e}", file=sys.stderr)
                return None, "error"


def call_model_gemini(client, model, user_prompt):
    """Synchronous Gemini call with one retry. Returns (text_or_None, finish_reason)."""
    from google.genai import types
    from google.genai import errors as genai_errors

    request = build_request("sync", model, user_prompt)["request"]
    config = types.GenerateContentConfig(
        system_instruction=request["system_instruction"]["parts"][0]["text"],
        temperature=request["generation_config"].get("temperature"),
        max_output_tokens=request["generation_config"].get("max_output_tokens"),
    )
    for attempt in range(2):
        try:
            r = client.models.generate_content(model=model, contents=request["contents"],
                                               config=config)
            finish = None
            if r.candidates:
                finish = getattr(r.candidates[0], "finish_reason", None)
                finish = getattr(finish, "name", finish)
            return (r.text or ""), finish
        except genai_errors.APIError as e:
            if attempt == 0:
                print(f"  API error, retrying after 60s: {e}", file=sys.stderr)
                time.sleep(60)
            else:
                print(f"  API error on retry, skipping chunk: {e}", file=sys.stderr)
                return None, "error"


def call_model_anthropic(client, model, user_prompt):
    """Synchronous Anthropic call with one retry. Returns (text_or_None, finish_reason)."""
    import anthropic
    params = build_request("sync", model, user_prompt)["params"]
    for attempt in range(2):
        try:
            r = client.messages.create(**params)
            # Reasoning models (e.g. claude-sonnet-5) emit a ThinkingBlock before
            # the TextBlock, so find the text block by type, not position.
            text_block = next((b for b in r.content if b.type == "text"), None)
            return (text_block.text if text_block else ""), r.stop_reason
        except anthropic.APIError as e:
            if attempt == 0:
                print(f"  API error, retrying after 60s: {e}", file=sys.stderr)
                time.sleep(60)
            else:
                print(f"  API error on retry, skipping chunk: {e}", file=sys.stderr)
                return None, "error"


def cmd_sync(args) -> None:
    import pandas as pd
    if not args.dry_run:
        guard_overwrite(args.output, force=args.force)
    by_topic = chunks_by_topic(args)
    provider = provider_for(args.model)
    client = None if args.dry_run else get_client_for(args.model)
    if provider == "gemini":
        call = call_model_gemini
    elif provider == "anthropic":
        call = call_model_anthropic
    else:
        call = call_model_openai
    results = []
    for topic in TARGET_TOPICS:
        for ci, chunk in enumerate(by_topic[topic]):
            if args.dry_run:
                print(f"  [dry-run] {topic} chunk {ci} (n={len(chunk)})")
                continue
            print(f"  calling {args.model} for {topic} chunk {ci} (n={len(chunk)})...")
            text, finish = call(client, args.model, build_user_prompt(chunk))
            if text is None:
                continue
            if finish == "length":
                print(f"  [WARN] {topic} chunk {ci} hit the output cap (truncated).",
                      file=sys.stderr)
            results.append({"topic": topic, "chunk_index": ci,
                            "n_preferences": len(chunk), "finish_reason": finish,
                            "normalized_preferences": text})
    if args.dry_run:
        print("\nDry run complete (no API calls made).")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"\nSaved {len(results)} chunk result(s) to '{args.output}'.")


# ---------------------------------------------------------------------------
# prepare (one batch file per use case)
# ---------------------------------------------------------------------------

def cmd_prepare(args) -> None:
    by_topic = chunks_by_topic(args)
    args.batch_dir.mkdir(parents=True, exist_ok=True)
    guard_glob(args.batch_dir, "batch_*.jsonl", force=args.force)
    for old in args.batch_dir.glob("batch_*.jsonl"):
        if args.force:
            old.unlink()

    n_files = n_req = 0
    for topic in TARGET_TOPICS:
        chunks = by_topic[topic]
        if not chunks:
            print(f"  {topic}: no preferences, no batch file")
            continue
        # One batch per use case, split into parts only if the token budget is hit.
        part = 0
        fh = None
        token_count = 0

        def open_part():
            nonlocal fh, part, token_count, n_files
            if fh is not None:
                fh.close()
                part += 1
            fh = (args.batch_dir / f"batch_{topic}_{part}.jsonl").open("w", encoding="utf-8")
            token_count = 0
            n_files += 1

        open_part()
        for ci, chunk in enumerate(chunks):
            user = build_user_prompt(chunk)
            est = (len(SYSTEM_PROMPT) + len(user)) // 4 + MAX_COMPLETION_TOKENS
            if token_count and token_count + est > args.max_batch_tokens:
                open_part()
            req = build_request(f"{topic}__{ci}", args.model, user)
            fh.write(json.dumps(req, ensure_ascii=False) + "\n")
            token_count += est
            n_req += 1
        if fh is not None:
            fh.close()
        print(f"  {topic}: {len(chunks)} request(s) -> {part + 1} batch file(s)")

    print(f"\nWrote {n_req} request(s) across {n_files} batch file(s) in {args.batch_dir}/")
    print(f"Submit with: python comp_derived_crit/4_refine_preferences.py submit --model {args.model}")


# ---------------------------------------------------------------------------
# batch state / submit / poll / collect
# ---------------------------------------------------------------------------

def _state_file(batch_dir: Path) -> Path:
    return batch_dir / "state.json"


def read_state(batch_dir):
    p = _state_file(batch_dir)
    return json.loads(p.read_text()) if p.exists() else {"batches": []}


def write_state(batch_dir, state):
    _state_file(batch_dir).write_text(json.dumps(state, indent=2))


def _is_enqueued_limit_error(exc) -> bool:
    msg = str(getattr(exc, "message", "") or exc).lower()
    return "enqueued" in msg and "token" in msg and "limit" in msg


# Batch job terminal/success states, per provider (OpenAI: plain strings;
# Gemini: JobState enum names; Anthropic: batch-level processing_status only
# tracks in_progress/canceling/ended - per-request outcomes are read in collect).
_OPENAI_TERMINAL = {"completed", "failed", "expired", "cancelled"}
_GEMINI_TERMINAL = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED",
                    "JOB_STATE_EXPIRED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
_GEMINI_SUCCEEDED = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
_ANTHROPIC_TERMINAL = {"ended"}


def _is_terminal(status: str, provider: str) -> bool:
    if provider == "gemini":
        return status in _GEMINI_TERMINAL
    if provider == "anthropic":
        return status in _ANTHROPIC_TERMINAL
    return status in _OPENAI_TERMINAL


def _is_succeeded(status: str, provider: str) -> bool:
    if provider == "gemini":
        return status in _GEMINI_SUCCEEDED
    if provider == "anthropic":
        return status == "ended"
    return status == "completed"


def _refresh_statuses(client, batch_dir, state, provider: str = "openai") -> dict:
    for b in state["batches"]:
        if provider == "gemini":
            batch = client.batches.get(name=b["batch_id"])
            b["status"] = batch.state.name
            b["output_file_id"] = batch.dest.file_name if batch.dest else None
            b["error_file_id"] = None
        elif provider == "anthropic":
            batch = client.messages.batches.retrieve(b["batch_id"])
            b["status"] = batch.processing_status
            b["output_file_id"] = None  # no file; cmd_collect calls .results() directly
            b["error_file_id"] = None
        else:
            batch = client.batches.retrieve(b["batch_id"])
            b["status"] = batch.status
            b["output_file_id"] = getattr(batch, "output_file_id", None)
            b["error_file_id"] = getattr(batch, "error_file_id", None)
    write_state(batch_dir, state)
    return state


def cmd_submit(args) -> None:
    provider = provider_for(args.model)
    if getattr(args, "file", None):
        files = [Path(f) for f in args.file]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            sys.exit("ERROR: file(s) not found: " + ", ".join(missing))
    else:
        files = sorted(args.batch_dir.glob("batch_*.jsonl"))
        if not files:
            sys.exit(f"ERROR: no batch_*.jsonl in {args.batch_dir}. Run `prepare` first.")
    client = get_client_for(args.model)
    state = read_state(args.batch_dir)
    state["provider"] = provider
    if getattr(args, "fresh", False):
        bak = archive_file(_state_file(args.batch_dir))
        if bak:
            print(f"--fresh: archived previous submit state -> {bak}")
        state = {"batches": [], "provider": provider}

    explicit = bool(getattr(args, "file", None))
    for path in files:
        prior = next((b for b in state["batches"] if b["file"] == path.name), None)
        if prior and not explicit:
            print(f"skip (already submitted): {path.name}")
            continue
        if prior:
            print(f"resubmitting {path.name} (replaces prior batch {prior['batch_id']})")
            state["batches"] = [b for b in state["batches"] if b is not prior]
            write_state(args.batch_dir, state)
        print(f"uploading {path.name} ...")
        if provider == "anthropic":
            # Split on the literal "\n" record terminator, not .splitlines() - the
            # latter also breaks on U+2028/U+2029/NEL, which can appear raw inside a
            # JSON string here since these files are written with ensure_ascii=False,
            # and would otherwise slice one JSON record into multiple broken pieces.
            requests = [json.loads(l) for l in path.read_text().split("\n") if l.strip()]
            batch = client.messages.batches.create(requests=requests)
            state["batches"].append({"file": path.name, "file_id": None,
                                     "batch_id": batch.id, "status": batch.processing_status})
            write_state(args.batch_dir, state)
            print(f"  -> batch {batch.id} ({batch.processing_status})")
            continue
        if provider == "gemini":
            from google.genai import types
            uploaded = client.files.upload(
                file=str(path),
                config=types.UploadFileConfig(display_name=path.stem, mime_type="jsonl"))
            batch = client.batches.create(model=args.model, src=uploaded.name,
                                          config={"display_name": path.stem})
            state["batches"].append({"file": path.name, "file_id": uploaded.name,
                                     "batch_id": batch.name, "status": batch.state.name})
            write_state(args.batch_dir, state)
            print(f"  -> batch {batch.name} ({batch.state.name})")
            continue
        up = client.files.create(file=path.open("rb"), purpose="batch")
        while True:
            try:
                batch = client.batches.create(input_file_id=up.id, endpoint=ENDPOINT,
                                              completion_window=COMPLETION_WINDOW)
                break
            except Exception as e:  # noqa: BLE001
                if not _is_enqueued_limit_error(e):
                    raise
                print(f"  enqueued-token limit reached; waiting {args.interval}s ...")
                _refresh_statuses(client, args.batch_dir, state, provider)
                time.sleep(args.interval)
        state["batches"].append({"file": path.name, "file_id": up.id,
                                 "batch_id": batch.id, "status": batch.status})
        write_state(args.batch_dir, state)
        print(f"  -> batch {batch.id} ({batch.status})")
    print(f"\nSubmitted {len(state['batches'])} batch(es). "
          f"Run: python comp_derived_crit/4_refine_preferences.py poll --model {args.model}")


def cmd_poll(args) -> None:
    provider = provider_for(args.model)
    client = get_client_for(args.model)
    state = read_state(args.batch_dir)
    if not state["batches"]:
        sys.exit("ERROR: no batches in state.json. Run `submit` first.")
    state = _refresh_statuses(client, args.batch_dir, state, provider)
    all_done = True
    for b in state["batches"]:
        print(f"  {b['file']}: {b['status']}")
        if not _is_terminal(b["status"], provider):
            all_done = False
    if all_done:
        print(f"\nAll batches finished. Run: python comp_derived_crit/4_refine_preferences.py "
              f"collect --model {args.model}")
        sys.exit(0)
    print("\nStill processing. Re-run `poll` later (batches complete within 24h).")
    sys.exit(1)


def _parse_result_openai(o):
    cid = o.get("custom_id") or ""
    body = (o.get("response") or {}).get("body") or {}
    try:
        choice = body["choices"][0]
        text = choice["message"]["content"] or ""
        finish = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError):
        text, finish = "", None
    return cid, text, finish


def _parse_result_gemini(o):
    cid = o.get("key") or ""
    resp = o.get("response") or {}
    try:
        text = resp["candidates"][0]["content"]["parts"][0]["text"] or ""
    except (KeyError, IndexError, TypeError):
        text = ""
    try:
        finish = resp["candidates"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError):
        finish = None
    return cid, text, finish


def cmd_collect(args) -> None:
    import pandas as pd
    provider = provider_for(args.model)
    client = get_client_for(args.model)
    state = _refresh_statuses(client, args.batch_dir, read_state(args.batch_dir), provider)

    rows = []
    n_err = 0
    for b in state["batches"]:
        if not _is_succeeded(b["status"], provider):
            print(f"WARNING: {b['file']} status={b['status']} - skipping.")
            continue
        if provider == "anthropic":
            lines = []
            for result in client.messages.batches.results(b["batch_id"]):
                lines.append(json.dumps(result.model_dump(mode="json")))
                topic, _, ci = (result.custom_id or "").rpartition("__")
                if result.result.type == "succeeded":
                    # Reasoning models (e.g. claude-sonnet-5) emit a ThinkingBlock
                    # before the TextBlock, so find the text block by type, not position.
                    text_block = next((b for b in result.result.message.content
                                       if b.type == "text"), None)
                    text = text_block.text if text_block else ""
                    finish = result.result.message.stop_reason
                else:
                    text, finish = "", None
                    n_err += 1
                rows.append({"topic": topic, "chunk_index": ci,
                             "finish_reason": finish, "normalized_preferences": text})
            (args.batch_dir / f"batch_output_{b['file']}").write_text("\n".join(lines),
                                                                      encoding="utf-8")
            continue
        if b.get("output_file_id"):
            if provider == "gemini":
                raw = client.files.download(file=b["output_file_id"])
                content = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            else:
                content = client.files.content(b["output_file_id"]).text
            (args.batch_dir / f"batch_output_{b['file']}").write_text(content, encoding="utf-8")
            parse = _parse_result_gemini if provider == "gemini" else _parse_result_openai
            for line in content.splitlines():
                if not line.strip():
                    continue
                cid, text, finish = parse(json.loads(line))
                topic, _, ci = cid.rpartition("__")
                rows.append({"topic": topic, "chunk_index": ci,
                             "finish_reason": finish, "normalized_preferences": text})
        if provider == "openai" and b.get("error_file_id"):
            err = client.files.content(b["error_file_id"]).text
            (args.batch_dir / f"batch_errors_{b['file']}").write_text(err, encoding="utf-8")
            n_err += sum(1 for l in err.splitlines() if l.strip())
            print(f"NOTE: {b['file']} had errored request(s); see "
                  f"{args.batch_dir / ('batch_errors_' + b['file'])}")

    guard_overwrite(args.output, force=args.force)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    n_parsed = sum(1 for r in rows if tp.parse_completion(r["normalized_preferences"]))
    print(f"\n  chunks collected : {len(rows)}")
    print(f"  parseable JSON   : {n_parsed}")
    print(f"  errored requests : {n_err}")
    print(f"  results -> {args.output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

MODEL_HELP = ("model to use (required, no default). Any OpenAI chat-completions "
             "model (e.g. gpt-5), any Gemini model (e.g. gemini-3.6-flash; requires "
             "GEMINI_API_KEY), or any Claude model (e.g. claude-sonnet-5; requires "
             "ANTHROPIC_API_KEY). Also picks the default --input "
             "(3_input_output/<model>/preferences_flat.csv) and default "
             "--batch-dir/--output (under 4_input_output/<model>/).")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add_build_args(sp):
        sp.add_argument("--model", required=True, help=MODEL_HELP)
        sp.add_argument("--input", type=Path, default=None)
        sp.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help=f"max preferences per request (default {CHUNK_SIZE}, <=250)")
        sp.add_argument("--no-dedup", action="store_true",
                        help="feed every preference row, not just unique strings per topic")
        sp.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                        help="dir with classifier results.parquet/.csv (default 1_input_output)")

    sp = sub.add_parser("sync", help="synchronous, chunk-by-chunk (immediate)")
    add_build_args(sp)
    sp.add_argument("--output", type=Path, default=None)
    sp.add_argument("--dry-run", action="store_true", help="report chunks, no API calls")
    sp.add_argument("--force", action="store_true", help="replace the output file")
    sp.set_defaults(func=cmd_sync)

    sp = sub.add_parser("prepare", help="build one batch file per use case")
    add_build_args(sp)
    sp.add_argument("--batch-dir", type=Path, default=None)
    sp.add_argument("--max-batch-tokens", type=int, default=MAX_BATCH_TOKENS)
    sp.add_argument("--force", action="store_true", help="replace existing batch files")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("submit", help="upload + create one batch per file")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--batch-dir", type=Path, default=None)
    sp.add_argument("--file", nargs="+", type=Path, default=None,
                    help="submit only these batch file(s)")
    sp.add_argument("--interval", type=int, default=120)
    sp.add_argument("--fresh", action="store_true",
                    help="archive prior state.json and submit all as a clean run")
    sp.set_defaults(func=cmd_submit)

    sp = sub.add_parser("poll", help="check batch status")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--batch-dir", type=Path, default=None)
    sp.set_defaults(func=cmd_poll)

    sp = sub.add_parser("collect", help="download results -> normalized_preferences.csv")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--batch-dir", type=Path, default=None)
    sp.add_argument("--output", type=Path, default=None)
    sp.add_argument("--force", action="store_true", help="replace the output file")
    sp.set_defaults(func=cmd_collect)

    args = p.parse_args()
    if getattr(args, "chunk_size", 0) and args.chunk_size > 250:
        sys.exit("ERROR: --chunk-size must be <= 250.")
    if hasattr(args, "input") and args.input is None:
        args.input = default_input(args.model)
    if hasattr(args, "batch_dir") and args.batch_dir is None:
        args.batch_dir = default_batch_dir(args.model)
    if hasattr(args, "output") and args.output is None:
        args.output = default_output(args.model)
    args.func(args)


if __name__ == "__main__":
    main()
