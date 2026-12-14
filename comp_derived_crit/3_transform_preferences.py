#!/usr/bin/env python3
"""
3_transform_preferences.py

Flattens the JSON `completion` column from 2_preference_explanations.py output into
a tidy CSV with columns:

    id, turn, model, preference

The `preference` column combines each top-level preference with each of its
detailed preferences, formatted as:

    "<preference> > <detailed_preference>"

A top-level preference that has no detailed preferences is emitted on its own
(just "<preference>").

Usage:
    python comp_derived_crit/3_transform_preferences.py [input.csv] [output.csv] --model MODEL

--model is required and picks the defaults when input/output are omitted:
    input  -> 2_input_output/<model>/results.csv
    output -> 3_input_output/<model>/preferences_flat.csv
Input may be the batch output (results.csv) or the sync output (results_sync.csv);
both have an `id, turn, model, completion` schema. Passing explicit input/output
paths overrides the --model-derived defaults (but --model must still be given).
"""

import csv
import json
import re
import sys
from pathlib import Path

from io_safety import guard_overwrite, SCRIPT_DIR


def default_input(model: str) -> Path:
    return SCRIPT_DIR / "2_input_output" / model / "results.csv"


def default_output(model: str) -> Path:
    return SCRIPT_DIR / "3_input_output" / model / "preferences_flat.csv"


def strip_json_fences(text: str) -> str:
    """Remove markdown ```json ... ``` fences (or the prompt's ``json" wrapper)."""
    text = text.strip()
    text = re.sub(r"^`+\s*json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^`+\s*", "", text)
    text = re.sub(r"\s*`+$", "", text)
    return text.strip()


def parse_completion(completion_text: str):
    """Parse the JSON dict from a completion. Returns the dict, or None on failure."""
    cleaned = strip_json_fences(completion_text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fall back to the outermost { ... } span.
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError as e:
                print(f"  [WARN] JSON parse error: {e}", file=sys.stderr)
        return None


def extract_rows(id_: str, turn: str, model: str, parsed: dict) -> list[dict]:
    """One row per "<preference> > <detailed_preference>" combination.

    A top-level preference with no detailed preferences yields just the preference.
    """
    rows = []

    def make_row(preference: str) -> dict:
        return {"id": id_, "turn": turn, "model": model, "preference": preference}

    for pref_obj in parsed.get("preferences", []) or []:
        if not isinstance(pref_obj, dict):
            continue
        top_pref = (pref_obj.get("preference") or "").strip()
        details = pref_obj.get("detailed_preferences", []) or []

        emitted = False
        for detail_obj in details:
            if not isinstance(detail_obj, dict):
                continue
            detail = (detail_obj.get("detailed_preference") or "").strip()
            if top_pref and detail:
                rows.append(make_row(f"{top_pref} > {detail}"))
                emitted = True
            elif detail:
                rows.append(make_row(detail))
                emitted = True

        # No detailed preferences -> emit the top-level preference alone.
        if top_pref and not emitted:
            rows.append(make_row(top_pref))

    return rows


def _open_reader(f):
    """DictReader that auto-detects comma vs tab delimiter."""
    sample = f.read(8192)
    f.seek(0)
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",\t").delimiter
    except csv.Error:
        delim = ","
    return csv.DictReader(f, delimiter=delim)


def transform(input_path: str, output_path: str, force: bool = False) -> None:
    guard_overwrite(output_path, force=force)  # never wipe by default
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    output_rows = []
    n_in = n_skip = n_bad = 0

    with open(input_path, newline="", encoding="utf-8") as f:
        reader = _open_reader(f)
        for line_num, row in enumerate(reader, start=2):  # header is line 1
            n_in += 1
            id_ = (row.get("id") or "").strip()
            turn = (row.get("turn") or "").strip()
            model = (row.get("model") or "").strip()
            completion = (row.get("completion") or "").strip()

            if not completion:
                print(f"  [SKIP] Line {line_num}: empty completion", file=sys.stderr)
                n_skip += 1
                continue

            parsed = parse_completion(completion)
            if parsed is None:
                print(f"  [SKIP] Line {line_num}: could not parse JSON", file=sys.stderr)
                n_bad += 1
                continue

            rows = extract_rows(id_, turn, model, parsed)
            if not rows:
                print(f"  [INFO] Line {line_num}: no preferences found", file=sys.stderr)
            output_rows.extend(rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "turn", "model", "preference"])
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Done. Read {n_in} completion(s) "
          f"(skipped {n_skip} empty, {n_bad} unparseable); "
          f"wrote {len(output_rows)} preference rows to '{output_path}'.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Flatten preference JSON into a tidy CSV.")
    ap.add_argument("input", nargs="?", default=None)
    ap.add_argument("output", nargs="?", default=None)
    ap.add_argument("--model", required=True,
                    help="picks 2_input_output/<model>/results.csv as the default "
                         "input and 3_input_output/<model>/ as the default output "
                         "dir; ignored if input/output are given explicitly")
    ap.add_argument("--force", action="store_true",
                    help="explicitly replace the output file (off by default)")
    a = ap.parse_args()
    input_path = a.input or default_input(a.model)
    output_path = a.output or default_output(a.model)
    transform(input_path, output_path, force=a.force)
