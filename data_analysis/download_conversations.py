"""Download the raw survey conversation logs used by analysis.ipynb.

NOTE: The source dataset (rachelmkim/survey-llm-leaderboard-data) is PRIVATE and
will not be released, because the raw conversations may contain identifying
information. Instead, an anonymized version has been released:
    https://huggingface.co/datasets/rachelmkim/llm-leaderboard-dataset
This script is included for transparency about how the analysis inputs were
obtained; it only works for authors with access to that dataset.

Reads HF_TOKEN from the repo-root .env or the environment. Files are saved to
<repo root>/data/conversations/, which is where analysis.ipynb reads them from
(../data/conversations).
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

# Private dataset (not publicly released); requires an HF_TOKEN with access.
REPO_ID = "rachelmkim/survey-llm-leaderboard-data"
FOLDER = "conversations"
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN not found in .env or environment.")

    try:
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            allow_patterns=[f"{FOLDER}/*", f"{FOLDER}/**"],
            local_dir=DATA_ROOT,
            token=token,
        )
    except (RepositoryNotFoundError, GatedRepoError):
        sys.exit(
            f"Could not access {REPO_ID}. This dataset is private and not publicly "
            "released; only authors with access can download the raw conversations."
        )

    target = DATA_ROOT / FOLDER
    files = [p for p in target.rglob("*") if p.is_file()] if target.exists() else []
    print(f"Downloaded {len(files)} files to {target}")


if __name__ == "__main__":
    main()
