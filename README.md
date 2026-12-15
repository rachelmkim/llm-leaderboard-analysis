# Code for "What’s Lost in Leaderboards? Use-Case-Specific Criteria for Preference-Based LLM Leaderboards"

`comp_derived_crit/` contains the code used to create with the computationally-derived criteria, beginning with sampling from the [Arena dataset](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k).

`data_analysis/` contains the code used to analyze the data from the think-aloud interviews and the survey. 

`data_analysis/analysis.ipynb` uses the raw interview and survey data; the anonymized version can be accessed here: https://huggingface.co/datasets/rachelmkim/llm-leaderboard-dataset

### Pre-processing (`data_analysis/`)

All scripts read from and write to `data/` at the repo root (the notebook reads it as `../data`), and can be run from any directory.

- `cleanup.py` cleans the raw Qualtrics exports (`data/qualtrics-data/batch-*/`) into `data/qualtrics-data/cleaned/{EV,ER,RV,RR,SV,SR}_cleaned.csv`: it removes rejected participants, normalizes curly quotes, discards responses after a participant reports a problem at a checkpoint question, drops incomplete responses, and labels each response with its recruitment batch. The rejected Prolific IDs are redacted in this release, so the script cannot reproduce the exclusions exactly.
- `download_conversations.py` downloads the raw survey conversation logs into `data/conversations/`. **These come from a private Hugging Face dataset (`rachelmkim/survey-llm-leaderboard-data`) that will not be released**; the script is included for transparency and only works for authors with access (via `HF_TOKEN` in a repo-root `.env`). See the link above for the release of the anonymized dataset.