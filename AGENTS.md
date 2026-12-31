# AI text detector and humanizer

Research project: detect AI text with naive Bayes / logistic regression, then humanize it by swapping the words the model flags. Notebooks live in `notebooks/`. Datasets live in `data/`: the earliest ones in `data/legacy/` (root CSVs, labeled `type` 0 = human, 1 = AI), and each later round in its own subdirectory.

- Setup: `uv venv && uv pip install -r requirements.txt`
- Dataset prompt: `prompts/dataset-generation.md`
- Model keys go in `.env` (gitignored), never in the repo.
- Shared repo (friends push here): work on a branch and open a PR.
