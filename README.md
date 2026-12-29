# Attributions
I generated the AI text myself with ChatGPT. 

## Study Abstracts
https://github.com/BushraAlhijawi/AI-Generated-Text-AIGTxt-dataset/tree/main

## Writing Prompts:

https://www.kaggle.com/datasets/ratthachat/writing-prompts

## Data sources for combined file:
- [Project Gutenberg](https://www.gutenberg.org/)
- [PLOS ONE](https://journals.plos.org/plosone/)
- [Royal Society Open Science](https://royalsocietypublishing.org/journal/rsos)
- [OpenStax](https://openstax.org/)
- [Wikinews Dataset](https://huggingface.co/datasets/malteos/wikinews-tmp2)
- [Stanford IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)
- [Stack Exchange Data Archive](https://archive.org/details/stackexchange)
- [Europe PMC](https://europepmc.org/)

# Thank you!

## DeepSeek dataset (`data/deepseek/`)

A 10,000-text balanced set (5,000 human / 5,000 DeepSeek). The AI half was
generated with `[FW] DeepSeek 4.1 Flash - Fireworks` through the router; the
human half reuses the two sources above, topped up with more AIGTxt abstracts.
See `data/deepseek/README.md` for details.

## Detector model

The current champion detector, a DistilBERT fine-tuned on the mirror-pair, multi-pipeline, and register-diverse data in this repo, is hosted on Hugging Face: [roowus/ai-text-detector-distilbert](https://huggingface.co/roowus/ai-text-detector-distilbert). Its model card lists the measured results and the known limits.

## Human text pools

The 187k-passage pre-2022 human library (six registers, with date proofs) is on Hugging Face: [roowus/ai-detector-human-pools](https://huggingface.co/datasets/roowus/ai-detector-human-pools). The champion's exact training file is `data/pools_train/train_b.csv` in this repo.
