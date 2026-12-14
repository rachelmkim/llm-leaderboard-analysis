#!/usr/bin/env python3
"""
smoke_test.py

Quick end-to-end smoke test of the full pipeline with REAL, synchronous API calls
on a tiny sample (default 3 conversations). It does NOT use the Batch API — it
exercises the same library functions the real scripts use, stage by stage:

    1. 1_classify_topics      -> topic per conversation        (gpt-5-mini)
    2. 2_preference_explanations -> per-turn preference JSON    (gpt-5)
    3. 3_transform_preferences   -> flat "<pref> > <detail>"    (no API)
    4. 4_refine_preferences      -> normalized preferences      (gpt-5)

Purpose is to confirm the plumbing + API calls work, not to produce real data.
To guarantee every stage runs, if no sampled conversation lands in the three
target topics it falls back to running the preference stages on all sampled rows.

Usage:
    python comp_derived_crit/smoke_test.py [--sample N] [--context-messages K]

Requires OPENAI_API_KEY (env var or .env). Writes intermediates to work_pref/smoke/.
"""

import argparse
import importlib
import itertools
import json
import random
import sys
import traceback
from datetime import datetime
from pathlib import Path

ct = importlib.import_module("1_classify_topics")
pe = importlib.import_module("2_preference_explanations")
tp = importlib.import_module("3_transform_preferences")
rp = importlib.import_module("4_refine_preferences")
from io_safety import SCRIPT_DIR

DATASET = "lmarena-ai/arena-human-preference-140k"
SPLIT = "train"
# Each run writes to its own timestamped subdir, so smoke runs never overwrite
# each other (set per-run in main()).
SMOKE_DIR = SCRIPT_DIR / "work_pref" / "smoke"


def banner(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def classify_one(client, prompt: str, conv_a, context_messages: int) -> str:
    """Synchronous topic classification for one conversation (gpt-5-mini)."""
    text = ct.format_conversation(conv_a, context_messages=context_messages)
    resp = client.chat.completions.create(
        model=ct.MODEL,
        messages=[{"role": "system", "content": prompt},
                  {"role": "user", "content": text}],
        reasoning_effort=ct.REASONING_EFFORT,
        max_completion_tokens=ct.MAX_COMPLETION_TOKENS,
    )
    return ct.normalize_label(resp.choices[0].message.content)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=3,
                    help="number of conversations to test (default 3)")
    ap.add_argument("--context-messages", type=int, default=10)
    args = ap.parse_args()

    client = pe.get_client()       # loads .env, checks OPENAI_API_KEY
    prompt = ct.load_prompt()      # reads 1_prompt.txt
    valid_labels = ct.parse_labels(prompt)
    global SMOKE_DIR
    SMOKE_DIR = SMOKE_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)  # fresh per-run dir, never clobbers
    rng = random.Random(pe.SEED)
    stage_ok = {}

    # ---- load a small sample ------------------------------------------------
    banner(f"Loading {args.sample} conversation(s) from {DATASET}")
    from datasets import load_dataset
    ds = load_dataset(DATASET, split=SPLIT, streaming=True)
    sample = []
    for row in itertools.islice(ds, args.sample):
        sample.append({
            "id": str(row.get("id")),
            "conversation_a": row.get("conversation_a"),
            "conversation_b": row.get("conversation_b"),
            "winner": row.get("winner"),
        })
    print(f"loaded {len(sample)} row(s): {[r['id'] for r in sample]}")

    # ---- stage 1: classify --------------------------------------------------
    banner("STAGE 1: classify_topics (gpt-5-mini, sync)")
    try:
        for r in sample:
            r["topic"] = classify_one(client, prompt, r["conversation_a"],
                                      args.context_messages)
            r["valid"] = r["topic"] in valid_labels
            print(f"  {r['id']}  ->  {r['topic']}  (valid={r['valid']})")
        # Persist the topic label for EVERY sampled conversation (like
        # 1_classify_topics.py's results.csv), not just the target-topic ones.
        _write_csv(SMOKE_DIR / "classified.csv", ["id", "topic", "valid"], sample)
        print(f"  -> wrote {SMOKE_DIR / 'classified.csv'}")
        stage_ok["classify"] = all(r.get("topic") for r in sample)
    except Exception:
        traceback.print_exc()
        stage_ok["classify"] = False
        sys.exit(_summary(stage_ok))

    # ---- choose rows for the preference stage -------------------------------
    selected = [r for r in sample if r["topic"] in pe.TARGET_TOPICS]
    if selected:
        print(f"\n{len(selected)} row(s) in target topics "
              f"{sorted(pe.TARGET_TOPICS)}.")
    else:
        print("\nNo sampled rows in target topics — falling back to ALL sampled "
              "rows so the remaining stages still run.")
        selected = sample

    # ---- stage 2: preference explanations -----------------------------------
    banner("STAGE 2: preference_explanations (gpt-5, sync, per turn)")
    completions = []
    try:
        for r in selected:
            users, aa, ab, n_turns = pe.conversation_turns(
                r["conversation_a"], r["conversation_b"])
            if n_turns == 0:
                print(f"  {r['id']}: empty conversation, skipping")
                continue
            system = pe.create_system_prompt(r["winner"])
            for turn in range(n_turns):
                invert = rng.choice([False, True])
                user = pe.create_user_prompt(users, aa, ab, r["winner"], invert, turn)
                for model in pe.MODELS:
                    body = pe.build_request("smoke", model, system, user)["body"]
                    text = pe._sync_call(client, body)
                    ok = pe._extract_json(text) is not None
                    print(f"  {r['id']} turn={turn} model={model} json_ok={ok}")
                    completions.append({"id": r["id"], "turn": turn, "model": model,
                                        "winner": r["winner"], "invert": invert,
                                        "completion": text, "json_ok": ok,
                                        "topic": r["topic"]})
        _write_csv(SMOKE_DIR / "results.csv",
                   ["id", "turn", "model", "winner", "invert", "completion",
                    "json_ok", "topic"], completions)
        stage_ok["explain"] = bool(completions) and any(c["json_ok"] for c in completions)
    except Exception:
        traceback.print_exc()
        stage_ok["explain"] = False
        sys.exit(_summary(stage_ok))

    # ---- stage 3: transform (no API) ----------------------------------------
    banner("STAGE 3: transform_preferences (flatten, no API)")
    flat = []
    try:
        for c in completions:
            parsed = tp.parse_completion(c["completion"])
            if parsed is None:
                print(f"  {c['id']} turn={c['turn']}: unparseable JSON, skipping")
                continue
            for row in tp.extract_rows(c["id"], c["turn"], c["model"], parsed):
                row["topic"] = c["topic"]
                flat.append(row)
        for row in flat[:10]:
            print(f"  {row['id']} [{row['topic']}] :: {row['preference']}")
        if len(flat) > 10:
            print(f"  ... (+{len(flat) - 10} more)")
        _write_csv(SMOKE_DIR / "preferences_flat.csv",
                   ["id", "turn", "model", "preference", "topic"], flat)
        stage_ok["transform"] = bool(flat)
    except Exception:
        traceback.print_exc()
        stage_ok["transform"] = False
        sys.exit(_summary(stage_ok))

    # ---- stage 4: refine (group by topic / use case) ------------------------
    banner("STAGE 4: refine_preferences (gpt-5, sync, by topic)")
    refined = []
    try:
        by_topic = {}
        for row in flat:
            by_topic.setdefault(row["topic"], []).append(row["preference"])
        for topic, prefs in by_topic.items():
            uniq = sorted(set(p for p in prefs if p))
            print(f"  topic={topic}: {len(prefs)} rows -> {len(uniq)} unique")
            if not uniq:
                continue
            chunk = uniq[:rp.CHUNK_SIZE]   # tiny sample -> single chunk
            text, finish = rp.call_model(client, rp.build_user_prompt(chunk))
            parsed = tp.parse_completion(text) if text else None
            print(f"    finish={finish}  parsed_items={len(parsed) if parsed else 'n/a'}")
            refined.append({"topic": topic, "n_preferences": len(chunk),
                            "finish_reason": finish, "normalized_preferences": text})
        _write_csv(SMOKE_DIR / "normalized_preferences.csv",
                   ["topic", "n_preferences", "finish_reason",
                    "normalized_preferences"], refined)
        stage_ok["refine"] = bool(refined) and all(
            r["finish_reason"] not in (None, "error") for r in refined)
    except Exception:
        traceback.print_exc()
        stage_ok["refine"] = False

    sys.exit(_summary(stage_ok))


def _write_csv(path: Path, fieldnames, rows) -> None:
    import csv
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def _summary(stage_ok: dict) -> int:
    banner("SMOKE TEST SUMMARY")
    order = ["classify", "explain", "transform", "refine"]
    for s in order:
        if s in stage_ok:
            print(f"  {s:10s}: {'PASS' if stage_ok[s] else 'FAIL'}")
        else:
            print(f"  {s:10s}: not reached")
    all_pass = len(stage_ok) == len(order) and all(stage_ok.values())
    print(f"\n  Overall: {'PASS ✅' if all_pass else 'FAIL ❌'}")
    print(f"  Intermediates written to {SMOKE_DIR}/")
    return 0 if all_pass else 1


if __name__ == "__main__":
    main()
