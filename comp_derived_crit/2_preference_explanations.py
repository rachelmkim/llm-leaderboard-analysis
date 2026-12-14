#!/usr/bin/env python3
"""Generate stylistic preference explanations for selected arena conversations.

For each conversation in `lmarena-ai/arena-human-preference-140k` whose classified
topic (from 1_classify_topics.py) is one of:

    specific_info, edit_or_critique_provided_text, relationships_and_personal_reflection

this asks a model WHY the USER preferred one assistant over the other, using the
preference-explanation prompt (system + user) and emitting the structured JSON
described in the system prompt.

Runs via the OpenAI or Gemini Batch API for cost (50% off + automatic prompt
caching) and is resumable/state-driven, mirroring 1_classify_topics.py:

    python comp_derived_crit/2_preference_explanations.py prepare --model MODEL [--limit N]
    python comp_derived_crit/2_preference_explanations.py submit  --model MODEL
    python comp_derived_crit/2_preference_explanations.py poll    --model MODEL  # repeat until complete
    python comp_derived_crit/2_preference_explanations.py collect --model MODEL

`--model` (required) picks the model: any OpenAI chat-completions model
(e.g. gpt-5, gpt-4o), any Gemini model (e.g. gemini-3.6-flash; see
https://ai.google.dev/gemini-api/docs), or any Claude model (e.g.
claude-sonnet-5; see https://platform.claude.com/docs/en/api/messages). Every
model's inputs/outputs live in their own `2_input_output/<model>/` subfolder,
so pass the same `--model` across prepare/submit/poll/collect for one run.

Convenience: `run` = prepare + submit; `finish` = poll-until-done + collect.

Requires OPENAI_API_KEY for OpenAI models, GEMINI_API_KEY (or GOOGLE_API_KEY)
for Gemini models, or ANTHROPIC_API_KEY for Claude models, and that
1_classify_topics.py has already produced 1_input_output/results.parquet
(id -> topic).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

# Reuse the robust content coercion (str | list-of-parts -> str) from the classifier.
_classify_topics = importlib.import_module("1_classify_topics")
_content_to_str = _classify_topics._content_to_str
from io_safety import guard_overwrite, guard_glob, archive_file, SCRIPT_DIR

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASET = "lmarena-ai/arena-human-preference-140k"
SPLIT = "train"
ENDPOINT = "/v1/chat/completions"
COMPLETION_WINDOW = "24h"

# Topics to include (must match the classifier's label spelling).
TARGET_TOPICS = {
    "specific_info",
    "edit_or_critique_provided_text",
    "relationships_and_personal_reflection",
}

# Model(s) to run per conversation. gpt-5* are reasoning models: we send
# reasoning_effort and NOT temperature. Kept for smoke_test.py's internal use;
# the CLI itself now picks a single model via --model (see DEFAULT_MODEL).
MODELS = ["gpt-5"]
DEFAULT_MODEL = "gpt-5"


def provider_for(model: str) -> str:
    """Which API a model name routes to: gemini-* -> Gemini, claude-* -> Anthropic,
    else OpenAI."""
    if model.startswith("gemini"):
        return "gemini"
    if model.startswith("claude"):
        return "anthropic"
    return "openai"


REASONING_EFFORT = "medium"   # real stylistic analysis (for gpt-5* models)
TEMPERATURE = 0               # for non-reasoning models (e.g. gpt-4o)
MAX_COMPLETION_TOKENS = 4000  # JSON dict + reasoning headroom
MAX_CHARS = 5000              # truncate each message to this many chars

SEED = 67                     # reproducible A/B inversion, matching the reference

# Batch limits: <=50,000 requests AND <=200 MB per input file.
MAX_REQUESTS_PER_FILE = 50_000
MAX_BYTES_PER_FILE = 190 * 1024 * 1024
# Accounts cap *enqueued* batch tokens, and the cap is model-specific: gpt-5 is
# only 3M (much lower than gpt-5-mini's 20M). We split files by an estimated token
# budget kept safely under that cap (estimate counts input + reserved output so a
# batch is never rejected). Override with --max-batch-tokens if your tier differs.
MAX_BATCH_TOKENS = 2_500_000

WORK_DIR = SCRIPT_DIR / "2_input_output" / DEFAULT_MODEL
# Directory holding the classifier output (results.parquet / results.csv) from
# 1_classify_topics.py. Default "1_input_output"; override with --results-dir (e.g. OLD_work).
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "1_input_output"
STATE_FILE = WORK_DIR / "state.json"
MAPPING_FILE = WORK_DIR / "mapping.parquet"
RESULTS_PARQUET = WORK_DIR / "results.parquet"
RESULTS_CSV = WORK_DIR / "results.csv"
SYNC_RESULTS_CSV = WORK_DIR / "results_sync.csv"


# ---------------------------------------------------------------------------
# Prompt construction (ported from Vodrahalli, K., Wei, W., & Zou, J. (2025). 
# Learning a Canonical Basis of Human Preferences from Binary Ratings. arXiv 
# preprint arXiv:2503.24150., adapted to the Arena schema)
# ---------------------------------------------------------------------------

def create_system_prompt(winner: str) -> str:
    if winner == "model_a":
        s = "preferred their interaction with `ASSISTANT_A`"
    elif winner == "model_b":
        s = "preferred their interaction with `ASSISTANT_B`"
    elif winner == "tie":
        s = "did not prefer their interaction with either assistant"
    else:
        s = "did not like their interaction with any assistant"
    return (
        """You are presented with two versions of a conversation between a person (`USER`) and an AI assistant (either `ASSISTANT_A` or
`ASSISTANT_B`). `USER` """ + s + """.

Given this information, determine the most likely stylistic reason(s) for `USER`'s preference. Output a JSON dictionary as:
RETURN FORMAT: {"preferences": [...<List of PREFERENCES>...], "topics": [...<List of TOPICS>], "persona": <one_sentence_about_what_kind_of_person_likely_has_this_preference>}
PREFERENCES: {"preference": <high_level_reason_for_preference>, "qualifier": <directionality_or_qualifier_for_preference>, "detailed_preferences": [...<List of DETAILED_PREFERENCES based on this preference>...]}
DETAILED_PREFERENCES: {"detailed_preference": <more_specific_reasoning_for_preference>, "qualifier": <directionality_or_qualifier_for_detailed_preference>}
TOPICS: {"topic_category": <category_of_conversation>, "topic": <high_level_topic>, "subtopics": [...<more_specific_topic>...]}

Precede the JSON dict with ``json" and postcede it with "```". Adhere to these rules:
    1. Never include Assistant names.
    2. Avoid bias--your analysis cannot be influenced by either the order of the responses or the assistant names.
    3. Reasons should focus on the style, formatting, tone, relevancy, language usage, and related aspects of the response.
    4. Reasons must be relative to the preferred conversation--what did the preferred response(s) do better.
    5. Reasons must be specific enough to say why the preferred conversation is actually preferred.
    6. Reasons must be stated in neutral terms without qualifiers or directions (e.g., do not say 'more ...' or 'less ...').
Qualifiers are specified separately.
7. Each reason and topic must be distinct and non-overlapping.
8. Do not use 'and' or similar joining words--just add an additional reason/topic to the output list.
9. Each reason and topic must be as general as possible, while still conveying its essence.
"""
    )


def split_turns(conversation):
    """Split a conversation_a/_b list into ordered user and assistant message texts."""
    users, assts = [], []
    for turn in conversation or []:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = _content_to_str(turn.get("content"))[:MAX_CHARS]
        if role == "user":
            users.append(content)
        elif role == "assistant":
            assts.append(content)
    return users, assts


def _winner_str(winner: str, invert: bool) -> str:
    """Reminder phrasing for the final turn, accounting for A/B inversion."""
    if winner == "model_a":
        return ("preferred their interaction with `ASSISTANT_B`" if invert
                else "preferred their interaction with `ASSISTANT_A`")
    if winner == "model_b":
        return ("preferred their interaction with `ASSISTANT_A`" if invert
                else "preferred their interaction with `ASSISTANT_B`")
    if winner == "tie":
        return "did not prefer their interaction with either assistant"
    return "did not like their interaction with any assistant"


def conversation_turns(conv_a, conv_b):
    """Align the two parallel conversations into per-turn message lists.

    Returns (users, assts_a, assts_b, n_turns), where index i is the i-th turn
    (0-indexed): users[i] is shared, assts_a[i]/assts_b[i] are the two responses.
    """
    users, assts_a = split_turns(conv_a)
    _, assts_b = split_turns(conv_b)
    n_turns = min(len(users), len(assts_a), len(assts_b))
    return users, assts_a, assts_b, n_turns


def create_user_prompt(users, assts_a, assts_b, winner: str, invert: bool,
                       up_to: int) -> str:
    """Build the CONVERSATION user message for turns 0..`up_to` (cumulative).

    Mirrors the reference per-turn handling, adapted to the arena schema (one
    winner per battle):
      - prior turns (0..up_to-1) show the winning side's response as context
        (model_a/model_b; ties/both_bad default to A), and
      - the decision turn (`up_to`) shows both ASSISTANT_A and ASSISTANT_B
        (optionally swapped when `invert` is set, to debias order), followed by
        the winner reminder.
    """
    # Winning side for prior-turn context; ties/both_bad default to A.
    kept = "b" if winner == "model_b" else "a"

    user_prompt = "CONVERSATION:"
    for i in range(up_to):
        resp = assts_a[i] if kept == "a" else assts_b[i]
        user_prompt += f"""
<MESSAGE #{i + 1}>
[USER]: {users[i]}
[ASSISTANT]: {resp}
</MESSAGE #{i + 1}>
"""

    a_text, b_text = assts_a[up_to], assts_b[up_to]
    if invert:
        a_text, b_text = b_text, a_text
    user_prompt += f"""
<MESSAGE #{up_to + 1}>
[USER]: {users[up_to]}
[ASSISTANT_A]: {a_text}
[ASSISTANT_B]: {b_text}
</MESSAGE #{up_to + 1}>

As a reminder, please answer keeping in mind that USER {_winner_str(winner, invert)}.
"""
    return user_prompt


def build_request(custom_id: str, model: str, system: str, user: str) -> dict:
    """Build one request in the batch-JSONL shape the target platform expects."""
    provider = provider_for(model)
    if provider == "gemini":
        request = {
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "system_instruction": {"parts": [{"text": system}]},
            "generation_config": {"temperature": TEMPERATURE,
                                  "max_output_tokens": MAX_COMPLETION_TOKENS},
        }
        return {"key": custom_id, "request": request}
    if provider == "anthropic":
        # `temperature` is deprecated/rejected for current Claude models (e.g.
        # claude-sonnet-5) - omit it, matching gpt-5*'s reasoning-model handling below.
        params = {
            "model": model,
            "max_tokens": MAX_COMPLETION_TOKENS,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        return {"custom_id": custom_id, "params": params}
    body = {
        "model": model,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    # gpt-5* are reasoning models: they accept reasoning_effort and reject temperature.
    if model.startswith("gpt-5"):
        body["reasoning_effort"] = REASONING_EFFORT
    else:
        body["temperature"] = TEMPERATURE
    return {"custom_id": custom_id, "method": "POST", "url": ENDPOINT, "body": body}


# ---------------------------------------------------------------------------
# Generic batch helpers
# ---------------------------------------------------------------------------

def read_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"batches": []}


def write_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2))


def get_client():
    try:  # optional: load OPENAI_API_KEY from a .env file if python-dotenv is present
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("ERROR: OPENAI_API_KEY not set (env var or .env file).")
    from openai import OpenAI
    return OpenAI()


def get_gemini_client():
    try:  # optional: load GEMINI_API_KEY/GOOGLE_API_KEY from a .env file
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("ERROR: GEMINI_API_KEY (or GOOGLE_API_KEY) not set (env var or .env file).")
    from google import genai
    return genai.Client()


def get_anthropic_client():
    try:  # optional: load ANTHROPIC_API_KEY from a .env file if python-dotenv is present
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


# ---------------------------------------------------------------------------
# shared selection / loading
# ---------------------------------------------------------------------------

def _load_classifier_results(results_dir):
    """Load the classifier's id -> topic table from results.parquet or results.csv."""
    import pandas as pd
    parquet, csv = results_dir / "results.parquet", results_dir / "results.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv)
    sys.exit(f"ERROR: neither {parquet} nor {csv} found. Run 1_classify_topics.py "
             "(prepare/submit/collect) first, or pass --results-dir to point at the "
             "directory holding results.parquet/.csv.")


def select_and_load_rows(limit=None, results_dir=DEFAULT_RESULTS_DIR) -> dict:
    """Return {id: (conversation_a, conversation_b, winner)} for rows whose
    classified topic is one of TARGET_TOPICS, optionally capped at `limit`.

    Topics come from the classifier results file (parquet or csv); the conversation
    content is then matched back from the lm-arena dataset by id.
    """
    from datasets import load_dataset
    from tqdm import tqdm

    # 1. Read topics from the classifier results and pick the target-topic ids.
    res = _load_classifier_results(results_dir)
    if "topic" not in res.columns or "id" not in res.columns:
        sys.exit("ERROR: classifier results must contain 'id' and 'topic' columns.")
    selected = res.loc[res["topic"].isin(TARGET_TOPICS), ["id", "topic"]]
    selected_ids = set(selected["id"].astype(str))
    print(f"classifier rows: {len(res):,}  ->  in target topics: {len(selected_ids):,}")
    for t in sorted(TARGET_TOPICS):
        print(f"    {t}: {int((selected['topic'] == t).sum()):,}")
    if not selected_ids:
        sys.exit("No rows matched the target topics. Nothing to do.")

    # 2. Match those ids against lm-arena to fetch the conversations.
    print(f"\nMatching {len(selected_ids):,} ids against {DATASET}...")
    ds = load_dataset(DATASET, split=SPLIT, streaming=True)
    rows = {}
    for row in tqdm(ds, desc="matching"):
        rid = str(row.get("id"))
        if rid in selected_ids and rid not in rows:
            rows[rid] = (row.get("conversation_a"), row.get("conversation_b"),
                         row.get("winner"))
            if limit and len(rows) >= limit:
                break
    return rows


# ---------------------------------------------------------------------------
# sync (quick real-time test, no batching)
# ---------------------------------------------------------------------------

def _sync_call(client, body) -> str:
    """One synchronous chat completion, with a single retry on transient errors."""
    import openai
    try:
        c = client.chat.completions.create(**body)
    except openai.APIError:
        time.sleep(20)
        c = client.chat.completions.create(**body)
    return (c.choices[0].message.content or "").strip()


def _sync_call_gemini(client, model, request) -> str:
    """One synchronous Gemini generate_content call, with a single retry."""
    from google.genai import types
    from google.genai import errors as genai_errors

    config = types.GenerateContentConfig(
        system_instruction=request["system_instruction"]["parts"][0]["text"],
        temperature=request["generation_config"].get("temperature"),
        max_output_tokens=request["generation_config"].get("max_output_tokens"),
    )
    try:
        r = client.models.generate_content(model=model, contents=request["contents"],
                                           config=config)
    except genai_errors.APIError:
        time.sleep(20)
        r = client.models.generate_content(model=model, contents=request["contents"],
                                           config=config)
    return (r.text or "").strip()


def _sync_call_anthropic(client, params) -> str:
    """One synchronous Anthropic Messages call, with a single retry."""
    import anthropic
    try:
        r = client.messages.create(**params)
    except anthropic.APIError:
        time.sleep(20)
        r = client.messages.create(**params)
    # Reasoning models (e.g. claude-sonnet-5) emit a ThinkingBlock before the
    # TextBlock, so find the text block by type, not position.
    text_block = next((b for b in r.content if b.type == "text"), None)
    return (text_block.text if text_block else "").strip()


def cmd_sync(args) -> None:
    import pandas as pd
    from tqdm import tqdm

    model = args.model
    provider = provider_for(model)
    client = get_client_for(model)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    rows = select_and_load_rows(args.limit, args.results_dir)

    rng = random.Random(SEED)
    out_rows = []
    for rid in tqdm(sorted(rows), desc="calling"):
        conv_a, conv_b, winner = rows[rid]
        users, assts_a, assts_b, n_turns = conversation_turns(conv_a, conv_b)
        if n_turns == 0:
            continue
        system = create_system_prompt(winner)
        for turn in range(n_turns):
            invert = rng.choice([False, True])
            user = create_user_prompt(users, assts_a, assts_b, winner, invert, turn)
            req = build_request("sync", model, system, user)
            if provider == "gemini":
                text = _sync_call_gemini(client, model, req["request"])
            elif provider == "anthropic":
                text = _sync_call_anthropic(client, req["params"])
            else:
                text = _sync_call(client, req["body"])
            ok = _extract_json(text) is not None
            print(f"\n=== id={rid}  turn={turn}  model={model}  winner={winner}  "
                  f"invert={invert}  json_ok={ok} ===")
            print(text)
            out_rows.append({"id": rid, "turn": turn, "model": model,
                             "winner": winner, "invert": invert,
                             "completion": text, "json_ok": ok})

    guard_overwrite(SYNC_RESULTS_CSV, force=getattr(args, "force", False))
    df = pd.DataFrame(out_rows)
    df.to_csv(SYNC_RESULTS_CSV, index=False)
    print(f"\nwrote {len(df)} result(s) -> {SYNC_RESULTS_CSV}")


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def cmd_prepare(args) -> None:
    import pandas as pd
    from tqdm import tqdm

    model = args.model
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # Never wipe by default: refuse if prior prepare outputs exist (unless --force).
    force = getattr(args, "force", False)
    stale = guard_glob(WORK_DIR, "batch_input_*.jsonl", force=force)
    guard_overwrite(MAPPING_FILE, force=force)
    for old in stale:
        old.unlink()

    rows = select_and_load_rows(args.limit, args.results_dir)

    # Build batch requests: one per (id, turn, model). Like the reference, a turn
    # is a cumulative prefix of the conversation, and A/B inversion is fixed per
    # (id, turn) and reused across models.
    max_batch_tokens = getattr(args, "max_batch_tokens", MAX_BATCH_TOKENS)
    rng = random.Random(SEED)
    map_rows = []
    file_idx = line_count = byte_count = token_count = 0
    fh = None

    def open_new_file():
        nonlocal fh, file_idx, line_count, byte_count, token_count
        if fh is not None:
            fh.close()
            file_idx += 1
        fh = (WORK_DIR / f"batch_input_{file_idx}.jsonl").open("w", encoding="utf-8")
        line_count = byte_count = token_count = 0

    open_new_file()
    n_req = n_skip = 0
    for rid in tqdm(sorted(rows), desc="building"):
        conv_a, conv_b, winner = rows[rid]
        users, assts_a, assts_b, n_turns = conversation_turns(conv_a, conv_b)
        if n_turns == 0:
            n_skip += 1
            continue
        system = create_system_prompt(winner)
        for turn in range(n_turns):  # 0-indexed cumulative turns
            invert = rng.choice([False, True])
            user = create_user_prompt(users, assts_a, assts_b, winner, invert, turn)
            custom_id = f"r{n_req}"
            map_rows.append({"custom_id": custom_id, "id": rid, "turn": turn,
                             "model": model, "winner": winner, "invert": invert})
            line = json.dumps(build_request(custom_id, model, system, user),
                              ensure_ascii=False) + "\n"
            encoded = len(line.encode("utf-8"))
            # Conservative enqueued-token estimate: input + reserved output.
            est_tokens = (len(system) + len(user)) // 4 + MAX_COMPLETION_TOKENS
            if (line_count >= MAX_REQUESTS_PER_FILE
                    or (byte_count + encoded) > MAX_BYTES_PER_FILE
                    or (token_count + est_tokens) > max_batch_tokens):
                open_new_file()
            fh.write(line)
            line_count += 1
            byte_count += encoded
            token_count += est_tokens
            n_req += 1
    if fh is not None:
        fh.close()

    pd.DataFrame(map_rows).to_parquet(MAPPING_FILE)
    n_files = file_idx + 1
    print()
    print(f"  conversations         : {len(rows):,}  (skipped empty: {n_skip:,})")
    print(f"  model                 : {model}")
    print(f"  total requests        : {n_req:,}  (one per id x turn)")
    print(f"  batch input files     : {n_files}")
    print(f"  mapping written       : {MAPPING_FILE}")
    print(f"\nInspect {WORK_DIR / 'batch_input_0.jsonl'}, then: "
          f"python comp_derived_crit/2_preference_explanations.py submit --model {model}")


# ---------------------------------------------------------------------------
# submit / poll
# ---------------------------------------------------------------------------

def _is_enqueued_limit_error(exc) -> bool:
    msg = str(getattr(exc, "message", "") or exc).lower()
    return "enqueued" in msg and "token" in msg and "limit" in msg


# Batch job terminal/success states, per provider (OpenAI: plain strings;
# Gemini: JobState enum names, e.g. "JOB_STATE_SUCCEEDED"; Anthropic: batch-level
# processing_status only tracks in_progress/canceling/ended - per-request outcomes
# (succeeded/errored/canceled/expired) are read per-result in cmd_collect instead).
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


def cmd_submit(args) -> None:
    model = args.model
    provider = provider_for(model)
    if getattr(args, "file", None):
        files = [Path(f) for f in args.file]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            sys.exit("ERROR: file(s) not found: " + ", ".join(missing))
    else:
        files = sorted(WORK_DIR.glob("batch_input_*.jsonl"))
        if not files:
            sys.exit("ERROR: no batch_input_*.jsonl files. Run `prepare` first.")
    client = get_client_for(model)
    interval = getattr(args, "interval", 120)
    # Explicitly naming files (--file) resubmits them even if already recorded.
    explicit = bool(getattr(args, "file", None))
    state = read_state()
    state["provider"] = provider
    if getattr(args, "fresh", False):
        bak = archive_file(STATE_FILE)
        if bak:
            print(f"--fresh: archived previous submit state -> {bak}")
        state = {"batches": [], "provider": provider}
    for path in files:
        prior = next((b for b in state["batches"] if b["file"] == path.name), None)
        if prior and not explicit:
            print(f"skip (already submitted): {path.name}")
            continue
        if prior:  # explicit resubmit: drop old record, track the new batch
            print(f"resubmitting {path.name} (replaces prior batch {prior['batch_id']}, "
                  f"status {prior.get('status')})")
            state["batches"] = [b for b in state["batches"] if b is not prior]
            write_state(state)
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
            write_state(state)
            print(f"  -> batch {batch.id} ({batch.processing_status})")
            continue
        if provider == "gemini":
            from google.genai import types
            uploaded = client.files.upload(
                file=str(path),
                config=types.UploadFileConfig(display_name=path.stem, mime_type="jsonl"))
            batch = client.batches.create(model=model, src=uploaded.name,
                                          config={"display_name": path.stem})
            state["batches"].append({"file": path.name, "file_id": uploaded.name,
                                     "batch_id": batch.name, "status": batch.state.name})
            write_state(state)
            print(f"  -> batch {batch.name} ({batch.state.name})")
            continue
        up = client.files.create(file=path.open("rb"), purpose="batch")
        # Throttle on the account's enqueued-token cap: wait for in-progress
        # batches to drain, then retry this same upload.
        while True:
            try:
                batch = client.batches.create(input_file_id=up.id, endpoint=ENDPOINT,
                                              completion_window=COMPLETION_WINDOW)
                break
            except Exception as e:  # noqa: BLE001 - inspect message, re-raise others
                if not _is_enqueued_limit_error(e):
                    raise
                print(f"  enqueued-token limit reached; waiting {interval}s for "
                      "in-progress batches to drain, then retrying...")
                _refresh_statuses(client, state, provider)
                for b in state["batches"]:
                    print(f"    {b['file']}: {b['status']}")
                time.sleep(interval)
        state["batches"].append({"file": path.name, "file_id": up.id,
                                 "batch_id": batch.id, "status": batch.status})
        write_state(state)
        print(f"  -> batch {batch.id} ({batch.status})")
    print(f"\nSubmitted {len(state['batches'])} batch(es). "
          f"Run: python comp_derived_crit/2_preference_explanations.py poll --model {model}")


def _refresh_statuses(client, state, provider: str = "openai") -> dict:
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
            rc = batch.request_counts
            done = rc.succeeded + rc.errored + rc.canceled + rc.expired
            b["counts"] = {"completed": done, "failed": rc.errored + rc.canceled + rc.expired,
                           "total": done + rc.processing}
        else:
            batch = client.batches.retrieve(b["batch_id"])
            b["status"] = batch.status
            b["output_file_id"] = getattr(batch, "output_file_id", None)
            b["error_file_id"] = getattr(batch, "error_file_id", None)
            counts = getattr(batch, "request_counts", None)
            if counts is not None:
                b["counts"] = {"completed": getattr(counts, "completed", None),
                               "failed": getattr(counts, "failed", None),
                               "total": getattr(counts, "total", None)}
    write_state(state)
    return state


def cmd_poll(args) -> None:
    model = args.model
    provider = provider_for(model)
    client = get_client_for(model)
    state = read_state()
    if not state["batches"]:
        sys.exit("ERROR: no batches in state.json. Run `submit` first.")
    state = _refresh_statuses(client, state, provider)
    all_done = True
    for b in state["batches"]:
        c = (b.get("counts") or {})
        prog = f" [{c.get('completed')}/{c.get('total')}]" if c.get("total") else ""
        print(f"  {b['file']}: {b['status']}{prog}")
        if not _is_terminal(b["status"], provider):
            all_done = False
    if all_done:
        print(f"\nAll batches finished. Run: python comp_derived_crit/2_preference_explanations.py "
              f"collect --model {model}")
        sys.exit(0)
    print("\nStill processing. Re-run `poll` later (batches complete within 24h).")
    sys.exit(1)


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------

def _parse_completion(line_obj):
    cid = line_obj.get("custom_id")
    body = (line_obj.get("response") or {}).get("body") or {}
    try:
        text = body["choices"][0]["message"]["content"]
        return cid, (text or "").strip()
    except (KeyError, IndexError, TypeError):
        return cid, None


def _parse_completion_gemini(line_obj):
    """Parse one line of a downloaded Gemini batch result file.

    Each line is `{"key": ..., "response": {...GenerateContentResponse...}}` on
    success or `{"key": ..., "error": {...}}` on a per-request failure.
    """
    cid = line_obj.get("key")
    resp = line_obj.get("response")
    if not resp:
        return cid, None
    try:
        text = resp["candidates"][0]["content"]["parts"][0]["text"]
        return cid, (text or "").strip()
    except (KeyError, IndexError, TypeError):
        return cid, None


def _extract_json(text: str):
    """Best-effort: pull the JSON dict out of the ```json ... ``` wrapper."""
    if not isinstance(text, str) or not text:
        return None
    s = text
    if "```" in s:
        s = s.split("```", 2)[1] if s.count("```") >= 2 else s
        s = s[4:] if s.lstrip().lower().startswith("json") else s
        s = s.replace("json", "", 1) if s.lstrip().lower().startswith("json") else s
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        return json.loads(s[start:end + 1])
    except json.JSONDecodeError:
        return None


def cmd_collect(args) -> None:
    import pandas as pd

    model = args.model
    provider = provider_for(model)
    client = get_client_for(model)
    state = _refresh_statuses(client, read_state(), provider)

    cid_to_text = {}
    n_failed = 0
    for b in state["batches"]:
        if not _is_succeeded(b["status"], provider):
            print(f"WARNING: {b['file']} status={b['status']} - skipping.")
            continue
        if provider == "anthropic":
            # No output file to download: results() streams parsed result objects
            # directly. Still persist a local batch_output_* copy for parity/audit.
            lines = []
            for result in client.messages.batches.results(b["batch_id"]):
                lines.append(json.dumps(result.model_dump(mode="json")))
                if result.result.type == "succeeded":
                    # Reasoning models (e.g. claude-sonnet-5) emit a ThinkingBlock
                    # before the TextBlock, so find the text block by type, not position.
                    text_block = next((b for b in result.result.message.content
                                       if b.type == "text"), None)
                    text = text_block.text if text_block else ""
                    cid_to_text[result.custom_id] = (text or "").strip()
                else:
                    n_failed += 1
            (WORK_DIR / f"batch_output_{b['file']}").write_text("\n".join(lines),
                                                               encoding="utf-8")
            continue
        if b.get("output_file_id"):
            if provider == "gemini":
                raw = client.files.download(file=b["output_file_id"])
                content = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            else:
                content = client.files.content(b["output_file_id"]).text
            (WORK_DIR / f"batch_output_{b['file']}").write_text(content, encoding="utf-8")
            parse = _parse_completion_gemini if provider == "gemini" else _parse_completion
            for line in content.splitlines():
                if not line.strip():
                    continue
                cid, text = parse(json.loads(line))
                if cid is None:
                    continue
                if text:
                    cid_to_text[cid] = text
                else:
                    n_failed += 1
        if provider == "openai" and b.get("error_file_id"):
            err = client.files.content(b["error_file_id"]).text
            (WORK_DIR / f"batch_errors_{b['file']}").write_text(err, encoding="utf-8")
            n_err = sum(1 for l in err.splitlines() if l.strip())
            n_failed += n_err
            print(f"NOTE: {b['file']} had {n_err} errored request(s).")

    if not MAPPING_FILE.exists():
        sys.exit("ERROR: mapping.parquet missing. Re-run `prepare`.")
    mapping = pd.read_parquet(MAPPING_FILE)
    mapping["completion"] = mapping["custom_id"].map(cid_to_text)
    mapping["json_ok"] = mapping["completion"].map(lambda t: _extract_json(t) is not None)

    guard_overwrite(RESULTS_PARQUET, RESULTS_CSV, force=getattr(args, "force", False))
    out = mapping[["id", "turn", "model", "winner", "invert", "completion", "json_ok"]]
    out.to_parquet(RESULTS_PARQUET)
    out.to_csv(RESULTS_CSV, index=False)

    n = len(mapping)
    n_done = int(mapping["completion"].notna().sum())
    print()
    print(f"  requests total   : {n:,}")
    print(f"  completions       : {n_done:,}")
    print(f"  valid JSON        : {int(mapping['json_ok'].sum()):,}")
    print(f"  missing/failed    : {n - n_done + n_failed:,}")
    print(f"\n  results -> {RESULTS_CSV} and {RESULTS_PARQUET}")


# ---------------------------------------------------------------------------
# convenience + CLI
# ---------------------------------------------------------------------------

def cmd_run(args) -> None:
    cmd_prepare(args)
    cmd_submit(args)


def cmd_finish(args) -> None:
    model = args.model
    provider = provider_for(model)
    client = get_client_for(model)
    while True:
        state = _refresh_statuses(client, read_state(), provider)
        pending = [b for b in state["batches"] if not _is_terminal(b["status"], provider)]
        for b in state["batches"]:
            print(f"  {b['file']}: {b['status']}")
        if not pending:
            break
        print(f"  {len(pending)} still processing; sleeping {args.interval}s...\n")
        time.sleep(args.interval)
    cmd_collect(args)


MODEL_HELP = ("model to use (required). Any OpenAI chat-completions "
             "model (e.g. gpt-5, gpt-4o), any Gemini model (e.g. gemini-3.6-flash; "
             "requires GEMINI_API_KEY), or any Claude model (e.g. claude-sonnet-5; "
             "requires ANTHROPIC_API_KEY). Pass the same --model on every step of one "
             "run - inputs/outputs live under 2_input_output/<model>/.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("sync", help="run synchronously on a few rows for a quick test")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--limit", type=int, default=3,
                    help="conversations to process in real time (default 3)")
    sp.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                    help="dir with the classifier results.parquet/.csv (default 1_input_output)")
    sp.add_argument("--force", action="store_true",
                    help="explicitly replace existing outputs (off by default)")
    sp.set_defaults(func=cmd_sync)

    sp = sub.add_parser("prepare", help="build batch input JSONL files")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--limit", type=int, default=None,
                    help="only process the first N matching conversations (test runs)")
    sp.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                    help="dir with the classifier results.parquet/.csv (default 1_input_output)")
    sp.add_argument("--force", action="store_true",
                    help="explicitly replace existing outputs (off by default)")
    sp.add_argument("--max-batch-tokens", type=int, default=MAX_BATCH_TOKENS,
                    help=f"per-batch enqueued-token budget (default {MAX_BATCH_TOKENS:,}; "
                         "keep under your account's enqueued-token cap)")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("submit", help="upload files and create batches")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--file", nargs="+", type=Path, default=None,
                    help="submit only these specific .jsonl file(s) instead of every "
                         "batch_input_*.jsonl in the work dir")
    sp.add_argument("--interval", type=int, default=120,
                    help="seconds to wait between retries when the enqueued-token "
                         "cap is hit (OpenAI only; default 120)")
    sp.add_argument("--fresh", action="store_true",
                    help="archive any prior state.json and submit all current files "
                         "as a clean run (use after re-prepare; nothing is skipped)")
    sp.set_defaults(func=cmd_submit)

    sp = sub.add_parser("poll", help="check batch status (exit 0 when all done)")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.set_defaults(func=cmd_poll)

    sp = sub.add_parser("collect", help="download results -> results.csv/parquet")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--force", action="store_true",
                    help="explicitly replace existing results files (off by default)")
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("run", help="prepare + submit")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--limit", type=int, default=None)
    sp.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                    help="dir with the classifier results.parquet/.csv (default 1_input_output)")
    sp.add_argument("--force", action="store_true",
                    help="explicitly replace existing outputs (off by default)")
    sp.add_argument("--max-batch-tokens", type=int, default=MAX_BATCH_TOKENS)
    sp.add_argument("--interval", type=int, default=120)
    sp.add_argument("--fresh", action="store_true",
                    help="archive any prior state.json and submit as a clean run")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("finish", help="poll until done, then collect")
    sp.add_argument("--model", required=True, help=MODEL_HELP)
    sp.add_argument("--interval", type=int, default=300)
    sp.set_defaults(func=cmd_finish)

    args = p.parse_args()

    global WORK_DIR, STATE_FILE, MAPPING_FILE, RESULTS_PARQUET, RESULTS_CSV, SYNC_RESULTS_CSV
    model = args.model
    WORK_DIR = SCRIPT_DIR / "2_input_output" / model
    STATE_FILE = WORK_DIR / "state.json"
    MAPPING_FILE = WORK_DIR / "mapping.parquet"
    RESULTS_PARQUET = WORK_DIR / "results.parquet"
    RESULTS_CSV = WORK_DIR / "results.csv"
    SYNC_RESULTS_CSV = WORK_DIR / "results_sync.csv"

    args.func(args)


if __name__ == "__main__":
    main()
