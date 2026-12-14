#!/usr/bin/env python3
"""
5_write_preference_lists.py

Final step: reads 4_refine_preferences.py output
(4_input_output/<model>/normalized_preferences.csv) and writes one .txt file
per use case (topic), each containing every UNIQUE normalized preference, one
per line.

For each of the three target topics it parses the model's JSON list from every
chunk, collects the `normalized_preference` values (entries flagged with `error`
— i.e. combined preferences — are skipped), de-duplicates case-insensitively, and
writes them sorted, one per line.

--model is required (no default) and picks the defaults when --input/--out-dir
are omitted:
    input    -> 4_input_output/<model>/normalized_preferences.csv
    out-dir  -> 5_input_output/<model>/

Usage:
    python comp_derived_crit/5_write_preference_lists.py --model MODEL [--input PATH] [--out-dir DIR]
"""

import argparse
import importlib
import sys
from pathlib import Path

tp = importlib.import_module("3_transform_preferences")  # reuse the robust JSON parser
from io_safety import guard_overwrite, SCRIPT_DIR

TARGET_TOPICS = [
    "specific_info",
    "edit_or_critique_provided_text",
    "relationships_and_personal_reflection",
]


def default_input(model: str) -> Path:
    return SCRIPT_DIR / "4_input_output" / model / "normalized_preferences.csv"


def default_out_dir(model: str) -> Path:
    return SCRIPT_DIR / "5_input_output" / model


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="picks 4_input_output/<model>/normalized_preferences.csv as "
                         "the default input and 5_input_output/<model>/ as the default "
                         "output dir; ignored if --input/--out-dir are given explicitly")
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--force", action="store_true",
                    help="explicitly replace existing .txt files (off by default)")
    args = ap.parse_args()
    if args.input is None:
        args.input = default_input(args.model)
    if args.out_dir is None:
        args.out_dir = default_out_dir(args.model)

    if not args.input.exists():
        sys.exit(f"ERROR: {args.input} not found. Run 4_refine_preferences.py first.")
    df = pd.read_csv(args.input)
    for col in ("topic", "normalized_preferences"):
        if col not in df.columns:
            sys.exit(f"ERROR: input must have a '{col}' column.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Never wipe by default: refuse if any target .txt already exists.
    guard_overwrite(*[args.out_dir / f"normalized_{t}.txt" for t in TARGET_TOPICS],
                    force=args.force)

    for topic in TARGET_TOPICS:
        seen = set()          # lower-cased keys for case-insensitive dedup
        prefs = []            # first-seen original casing
        n_err = 0
        for cell in df.loc[df["topic"] == topic, "normalized_preferences"].dropna():
            parsed = tp.parse_completion(str(cell))
            if parsed is None:
                continue
            items = parsed if isinstance(parsed, list) else [parsed]
            for item in items:
                if not isinstance(item, dict):
                    continue
                norm = (item.get("normalized_preference") or "").strip()
                if not norm:
                    # combined-preference entries carry "error" instead.
                    if item.get("error"):
                        n_err += 1
                    continue
                key = norm.lower()
                if key not in seen:
                    seen.add(key)
                    prefs.append(norm)

        prefs.sort(key=str.lower)
        out_path = args.out_dir / f"normalized_{topic}.txt"
        out_path.write_text("\n".join(prefs) + ("\n" if prefs else ""), encoding="utf-8")
        note = f" ({n_err} combined/error skipped)" if n_err else ""
        print(f"{topic}: {len(prefs)} unique normalized preference(s){note} -> {out_path}")


if __name__ == "__main__":
    main()
