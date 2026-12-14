#!/usr/bin/env python3
"""
5_write_filtered_preference_lists.py

Keep only the normalized preferences that appear in more than a threshold fraction
(default 1%) of each use case's data, and resave the per-use-case .txt lists.

How frequency is measured (per use case / topic):
  - default `--by occurrences`: count of a normalized preference / total normalized
    preference occurrences in that use case.
  - `--by conversations`: number of distinct conversations containing it / number
    of conversations in that use case.

--model is required (no default) and picks the defaults below when
--normalized/--flat/--out-dir are omitted:

Inputs:
  --normalized 4_input_output/<model>/normalized_preferences.csv (4_refine_preferences.py output)
  --flat       3_input_output/<model>/preferences_flat.csv        (3_transform_preferences.py output)
  --results-dir 1_input_output                                    (id -> topic, 1_classify_topics.py)

Output: writes 5_input_output/<model>/normalized_filtered_<topic>.txt with only the
frequent preferences, overwriting any prior file at that path directly (the
unfiltered originals from 5_write_preference_lists.py live alongside it in the same
directory as normalized_<topic>.txt, so no local backup is kept here).
"""

import argparse
import importlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

tp = importlib.import_module("3_transform_preferences")  # robust JSON-list parser
from io_safety import SCRIPT_DIR

TARGET_TOPICS = [
    "specific_info",
    "edit_or_critique_provided_text",
    "relationships_and_personal_reflection",
]
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "1_input_output"


def default_normalized(model: str) -> Path:
    return SCRIPT_DIR / "4_input_output" / model / "normalized_preferences.csv"


def default_flat(model: str) -> Path:
    return SCRIPT_DIR / "3_input_output" / model / "preferences_flat.csv"


def default_out_dir(model: str) -> Path:
    return SCRIPT_DIR / "5_input_output" / model


def high_level(pref: str) -> str:
    return str(pref).split(" > ", 1)[0].strip()


def load_results(results_dir: Path):
    import pandas as pd
    for p in (results_dir / "results.parquet", results_dir / "results.csv"):
        if p.exists():
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    sys.exit(f"ERROR: no results.parquet/.csv in {results_dir} (pass --results-dir).")


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="picks 4_input_output/<model>/normalized_preferences.csv, "
                         "3_input_output/<model>/preferences_flat.csv, and "
                         "5_input_output/<model>/ as the defaults for --normalized/"
                         "--flat/--out-dir; ignored for any of those given explicitly")
    ap.add_argument("--normalized", type=Path, default=None)
    ap.add_argument("--flat", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--threshold", type=float, default=0.01,
                    help="minimum fraction to keep (default 0.01 = 1%%)")
    ap.add_argument("--by", choices=["occurrences", "conversations"],
                    default="occurrences", help="frequency denominator (default occurrences)")
    args = ap.parse_args()
    if args.normalized is None:
        args.normalized = default_normalized(args.model)
    if args.flat is None:
        args.flat = default_flat(args.model)
    if args.out_dir is None:
        args.out_dir = default_out_dir(args.model)

    for f in (args.normalized, args.flat):
        if not f.exists():
            sys.exit(f"ERROR: {f} not found.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. high-level preference -> normalized, per topic (skip error-flagged entries).
    norm_df = pd.read_csv(args.normalized)
    mapping = defaultdict(dict)   # topic -> {high_level_lower: normalized}
    for _, row in norm_df.iterrows():
        items = tp.parse_completion(row.get("normalized_preferences")) or []
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            hl = (it.get("preference") or "").strip()
            norm = (it.get("normalized_preference") or "").strip()
            if hl and norm:
                mapping[row["topic"]][hl.lower()] = norm

    # 2. preference occurrences with their topic.
    flat = pd.read_csv(args.flat)
    topics = load_results(args.results_dir)[["id", "topic"]].astype({"id": str})
    flat["id"] = flat["id"].astype(str)
    flat = flat.merge(topics, on="id", how="left")
    flat["hl"] = flat["preference"].map(high_level).str.lower()

    # 3. per use case: tally normalized preferences and keep those above threshold.
    for topic in TARGET_TOPICS:
        sub = flat[flat["topic"] == topic]
        tmap = mapping.get(topic, {})
        counts = Counter()
        convs = defaultdict(set)
        unmapped = 0
        for _, r in sub.iterrows():
            norm = tmap.get(r["hl"])
            if norm:
                counts[norm] += 1
                convs[norm].add(r["id"])
            else:
                unmapped += 1

        if args.by == "occurrences":
            denom = sum(counts.values())
            freq = {p: c / denom for p, c in counts.items()} if denom else {}
        else:  # conversations
            denom = sub["id"].nunique()
            freq = {p: len(s) / denom for p, s in convs.items()} if denom else {}

        kept = sorted((p for p, fr in freq.items() if fr > args.threshold), key=str.lower)
        out_path = args.out_dir / f"normalized_filtered_{topic}.txt"
        out_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")

        print(f"{topic}:")
        print(f"  occurrences mapped : {sum(counts.values()):,}  "
              f"(unmapped/no-norm: {unmapped:,})")
        print(f"  distinct normalized: {len(freq):,}  ->  kept (> {args.threshold:.0%}): {len(kept):,}")
        print(f"  wrote {out_path}")
        # show what was kept, with frequency, for transparency
        for p in sorted(kept, key=lambda p: -freq[p]):
            print(f"      {freq[p]*100:5.1f}%  {p}")
        print()


if __name__ == "__main__":
    main()
