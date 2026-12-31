# AI-text detector

This repo builds and evaluates a detector for AI-written English text. Work proceeds in rounds: generate or collect data, train, then score on a frozen benchmark at fixed false-positive rates. The current detector is a fine-tuned DistilBERT.

## Current results

The benchmark holds 14 genres and 11+ generators. No training text appears in it, verified by 8-word-shingle deduplication. Metrics use fixed false-positive rates instead of a single accuracy figure.

| metric | value |
|---|---|
| pooled ROC-AUC | 0.936 |
| recall at 1% false-positive rate | 8.0% (precision 88.8%) |
| recall at 5% false-positive rate | 64.0% (precision 92.7%) |
| Gemini 3.5, a vendor absent from training | AUC 0.989 |
| retraining with one model family removed | AUC change ≤ 0.02 |
| ESL student essays falsely flagged | ~0% |
| humanized AI (blader/humanizer), mean score | 0.83 vs 0.35 for human text |

Earlier rounds measured a word-pattern model at AUC 0.551 on the same benchmark, and a real HAN implementation at 0.611. The reports in `research/` explain those results and the failure modes behind them.

## Detector on Hugging Face

Model: [roowus/ai-text-detector-distilbert](https://huggingface.co/roowus/ai-text-detector-distilbert), with the training recipe, measured results, and limits on its model card.

Human-side training pools (187k pre-2022 passages, six registers): [roowus/ai-detector-human-pools](https://huggingface.co/datasets/roowus/ai-detector-human-pools).

## Repository layout

| path | contents |
|---|---|
| `data/phase0/` | frozen evaluation sets and manifests, never used in training |
| `data/pools/` | human text pools: scripts, manifests, and small samples |
| `data/pools_train/` | assembled training sets (`train_b.csv` trains the champion) |
| `data/register/`, `data/phase1/` | register-round and mirror-pair pilot datasets |
| `data/deepseek/`, `data/multifamily/`, `data/multipipeline/`, `data/humanized/`, `data/multifamily-humanized/`, `data/gemini_ood/` | generated datasets from each round, with per-directory manifests |
| `data/ood/` | family-holdout experiment outputs |
| `evaluation/` | the fixed-FPR harness, baseline scorer, and result JSONs |
| `research/` | written reports: papers review, commercial-detector survey, data strategy, probes, round results |
| `scripts/` | generation, assembly, training, and evaluation scripts |
| `tests/` | pytest suites, run before any round ships |
| `notebooks/` | the Colab training notebook |
| `data/legacy/` | the earliest datasets (Luna, Sol, Astra, the chat test set), kept for the record |
| `data/combined/` | the 10k combined human/AI set, still used in training |

The `data/legacy/` CSVs are from the early rounds: models trained on them learned formatting artifacts rather than authorship, so they are no longer used for training.

## Running it

```sh
uv venv && uv pip install -r requirements.txt
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install transformers
python -m pytest tests/ -q
```

Score a detector through the harness at fixed false-positive rates:

```sh
python evaluation/harness.py --help
```

Generation scripts read their model credentials from the environment. Each dataset directory has a `metadata.json` recording the model used, counts, and cost.

## Data sources and attributions

Human text: [AIGTxt abstracts](https://github.com/BushraAlhijawi/AI-Generated-Text-AIGTxt-dataset) (Alhijawi et al.), [writing prompts](https://www.kaggle.com/datasets/ratthachat/writing-prompts), Project Gutenberg, [PLOS ONE](https://journals.plos.org/plosone/), [Royal Society Open Science](https://royalsocietypublishing.org/journal/rsos), [OpenStax](https://openstax.org/), [Wikinews](https://huggingface.co/datasets/malteos/wikinews-tmp2), [IMDb](https://ai.stanford.edu/~amaas/data/sentiment/), [Stack Exchange archive](https://archive.org/details/stackexchange), [Europe PMC](https://europepmc.org/), HC3, RAID, M4, TuringBench, and Webis-TLDR-17.

AI text: generated per round with router-served models (DeepSeek 4.1 Flash, Claude Sonnet 5, GPT-4o, GLM 4.6, Qwen 3.8 Max, Kimi K3, MiniMax M3, Nemotron), plus base-model text from the GPT-2 output dataset and local GPT-2 and Pythia generations. The earliest AI abstracts were generated directly with ChatGPT. Per-round prompts and generation settings live in each dataset's `metadata.json` and the files under `prompts/`.

Thank you to the dataset authors above.
