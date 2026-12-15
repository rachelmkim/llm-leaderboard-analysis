import pandas as pd
import os
from pathlib import Path

# Paths resolve relative to this file, so the script can be run from any directory.
DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
QUALTRICS_DIR = DATA_ROOT / "qualtrics-data"

REJECTED_LISTS = {
    'EV': [
        'REDACTED-EV-1', 'REDACTED-EV-2', 'REDACTED-EV-3', 'REDACTED-EV-4', 'REDACTED-EV-5',
        'REDACTED-EV-6', 'REDACTED-EV-7', 'REDACTED-EV-8', 'REDACTED-EV-9', 'REDACTED-EV-10',
        'REDACTED-EV-11', 'REDACTED-EV-12', 'REDACTED-EV-13', 'REDACTED-EV-14', 'REDACTED-EV-15',
        'REDACTED-EV-16', 'REDACTED-EV-17', 'REDACTED-EV-18', 'REDACTED-EV-19', 'REDACTED-EV-20',
        'REDACTED-EV-21', 'REDACTED-EV-22', 'REDACTED-EV-23', 'REDACTED-EV-24', 'REDACTED-EV-25',
        'REDACTED-EV-26', 'REDACTED-EV-27', 'REDACTED-EV-28', 'REDACTED-EV-29', 'REDACTED-EV-30',
        'REDACTED-EV-31',
    ],
    'ER': [
        'REDACTED-ER-1', 'REDACTED-ER-2', 'REDACTED-ER-3', 'REDACTED-ER-4', 'REDACTED-ER-5',
        'REDACTED-ER-6', 'REDACTED-ER-7', 'REDACTED-ER-8', 'REDACTED-ER-9', 'REDACTED-ER-10',
        'REDACTED-ER-11', 'REDACTED-ER-12', 'REDACTED-ER-13', 'REDACTED-ER-14', 'REDACTED-ER-15',
        'REDACTED-ER-16', 'REDACTED-ER-17', 'REDACTED-ER-18', 'REDACTED-ER-19', 'REDACTED-ER-20',
        'REDACTED-ER-21', 'REDACTED-ER-22', 'REDACTED-ER-23', 'REDACTED-ER-24', 'REDACTED-ER-25',
        'REDACTED-ER-26', 'REDACTED-ER-27', 'REDACTED-ER-28', 'REDACTED-ER-29', 'REDACTED-ER-30',
        'REDACTED-ER-31',
    ],
    'RV': [
        'REDACTED-RV-1', 'REDACTED-RV-2',
    ],
    'RR': [
        'REDACTED-RR-1', 'REDACTED-RR-2', 'REDACTED-RR-3', 'REDACTED-RR-4', 'REDACTED-RR-5',
        'REDACTED-RR-6', 'REDACTED-RR-7', 'REDACTED-RR-8', 'REDACTED-RR-9', 'REDACTED-RR-10',
        'REDACTED-RR-11', 'REDACTED-RR-12', 'REDACTED-RR-13', 'REDACTED-RR-14', 'REDACTED-RR-15',
        'REDACTED-RR-16',
    ],
    'SV': [
        'REDACTED-SV-1', 'REDACTED-SV-2', 'REDACTED-SV-3', 'REDACTED-SV-4', 'REDACTED-SV-5',
        'REDACTED-SV-6', 'REDACTED-SV-7', 'REDACTED-SV-8', 'REDACTED-SV-9', 'REDACTED-SV-10',
        'REDACTED-SV-11', 'REDACTED-SV-12', 'REDACTED-SV-13', 'REDACTED-SV-14', 'REDACTED-SV-15',
        'REDACTED-SV-16', 'REDACTED-SV-17', 'REDACTED-SV-18', 'REDACTED-SV-19', 'REDACTED-SV-20',
        'REDACTED-SV-21', 'REDACTED-SV-22', 'REDACTED-SV-23', 'REDACTED-SV-24', 'REDACTED-SV-25',
        'REDACTED-SV-26', 'REDACTED-SV-27', 'REDACTED-SV-28', 'REDACTED-SV-29', 'REDACTED-SV-30',
        'REDACTED-SV-31', 'REDACTED-SV-32', 'REDACTED-SV-33', 'REDACTED-SV-34',
    ],
    'SR': [
        'REDACTED-SR-1', 'REDACTED-SR-2', 'REDACTED-SR-3', 'REDACTED-SR-4', 'REDACTED-SR-5',
        'REDACTED-SR-6', 'REDACTED-SR-7', 'REDACTED-SR-8', 'REDACTED-SR-9', 'REDACTED-SR-10',
        'REDACTED-SR-11', 'REDACTED-SR-12', 'REDACTED-SR-13', 'REDACTED-SR-14', 'REDACTED-SR-15',
        'REDACTED-SR-16', 'REDACTED-SR-17', 'REDACTED-SR-18', 'REDACTED-SR-19', 'REDACTED-SR-20',
        'REDACTED-SR-21', 'REDACTED-SR-22', 'REDACTED-SR-23', 'REDACTED-SR-24', 'REDACTED-SR-25',
        'REDACTED-SR-26', 'REDACTED-SR-27', 'REDACTED-SR-28', 'REDACTED-SR-29', 'REDACTED-SR-30',
        'REDACTED-SR-31', 'REDACTED-SR-32', 'REDACTED-SR-33', 'REDACTED-SR-34', 'REDACTED-SR-35',
    ],
}

CHECKPOINTS = ["Q6.2", "Q18.2", "Q24.2"]


def fix_quotes(s):
    return s.replace('‘', "'").replace('’', "'").replace('“', '"').replace('”', '"')


def clean_use_case(prefix, qualtrics_dir=QUALTRICS_DIR):
    """Reproduce, for one two-letter use-case/condition prefix (e.g. 'ER'), the same
    steps the original hand-edited cleanup.py applied one prefix at a time."""
    rejected = REJECTED_LISTS[prefix]
    batch5_dir = qualtrics_dir / "batch-5"

    batch5_file = next(f for f in os.listdir(batch5_dir) if f.startswith(prefix))
    df = pd.read_csv(batch5_dir / batch5_file)
    df = df.iloc[2:].copy()
    df = df[~(df['ProlificID'].isin(rejected))].copy()

    df = df.applymap(lambda x: fix_quotes(x) if isinstance(x, str) else x).copy()

    for col in CHECKPOINTS:
        if col not in df.columns:
            continue
        col_idx = df.columns.get_loc(col)
        # For each row where this question is "Yes", null all columns after it
        mask = df[col].str.strip().str.lower() == "yes (please describe)"
        df.loc[mask, df.columns[col_idx + 1:]] = None

    df = df[~(df['Q15.7'].isna())].copy()

    # Label rows with batch number: for each of the 5 cumulative batch exports,
    # find which batch each ProlificID first appeared in.
    batch_files = {
        i: next(f for f in os.listdir(qualtrics_dir / f"batch-{i}") if f.startswith(prefix))
        for i in range(1, 6)
    }
    batch_dfs = {
        i: pd.read_csv(qualtrics_dir / f"batch-{i}" / batch_files[i])
        for i in range(1, 6)
    }

    seen_ids = set()
    id_to_batch = {}
    for i in range(1, 6):
        current_ids = set(batch_dfs[i]["ProlificID"])
        new_ids = current_ids - seen_ids
        for pid in new_ids:
            id_to_batch[pid] = i
        seen_ids = current_ids  # batch-i's file already contains all prior batches

    df["batch_no"] = df["ProlificID"].map(id_to_batch).copy()
    return df


def main(output_dir=QUALTRICS_DIR / "cleaned"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for prefix in REJECTED_LISTS:
        df = clean_use_case(prefix)
        print(f"{prefix}: {len(df)}")
        df.to_csv(output_dir / f"{prefix}_cleaned.csv")


if __name__ == "__main__":
    main()
