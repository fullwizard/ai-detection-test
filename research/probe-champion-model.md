# What did the champion (pools-integrated, arm b) detector actually learn?

**Date:** 2026-12-25 · **Model:** `pools_b` — the pools-integrated arm (b) DistilBERT
(distilbert-base-uncased, max_len 320, 2 epochs, batch 16, lr 2e-5; training set =
`data/pools_train/train_b.csv` = PR#10 base 19.6k rows + 7.9k pre-LLM pools-human passages;
weights local-only, copied from the pools-integrated worktree into `models/pools_b/`).
Val AUC 0.974; frozen pooled AUC 0.936 (eval JSON; 0.939 with esl included in this probe's scoring).
**Constraints:** evaluation only, $0.00 spend. Methods identical to the Phase-1 probe
(`research/probe-what-model-learns.md`) for comparability; scripts
`scripts/probe_score.py`, `scripts/probe_analysis.py`, `scripts/probe5_attribution.py`
(now accept a `pools_b` slug), `scripts/probe_calibration.py` (new, calibration section).
Raw outputs: `research/probe_scores/pools_b*.json`, `pools_calibration.json`.

## Probe 1 — Humanized-text probe

Same paired design (multifamily 1,962 pairs via audit trail; deepseek 5,000 pairs), thresholds
on pooled frozen-eval humans (champion: 0.99920 @1% FPR, 0.99789 @5% FPR):

| group | n | mean P(AI) | median | flag@1% | flag@5% | Phase-1 mean |
|---|---|---|---|---|---|---|
| multifamily human | 2,000 | 0.352 | 0.042 | 0.3% | 7.2% | 0.220 |
| multifamily raw AI (8 labs) | 1,962 | 0.959 | 0.9990 | 28.4% | 77.0% | 0.590 |
| multifamily humanized AI | 1,962 | **0.884** | 0.9987 | 21.7% | 63.9% | 0.629 |
| deepseek human | 5,000 | 0.345 | 0.039 | 0.5% | 7.3% | 0.222 |
| deepseek raw AI (paired) | 5,000 | 0.917 | 0.9986 | 13.5% | 61.8% | 0.559 |
| deepseek humanized AI | 5,000 | **0.832** | 0.9979 | 9.7% | 49.7% | 0.589 |

(The 0.832 / 0.345 round numbers verify exactly.)

Paired (same text, raw → humanized):

| corpus | n pairs | Δ mean (humanized − raw) | P(humanized < raw) | AUC(raw vs humanized) | Phase-1 |
|---|---|---|---|---|---|
| multifamily | 1,962 | **−0.075** | 65.1% | **0.413** | +0.040 / 46.3% / 0.529 |
| deepseek | 5,000 | **−0.085** | 58.5% | **0.419** | +0.030 / 48.0% / 0.517 |

**The humanizer now works, directionally.** Phase 1 was a coin flip (AUC 0.52, scores went
*up*); the champion's scores drop on 59–65% of pairs (AUC 0.41–0.42). Confidence still does
not collapse: median stays 0.998, and only 16.3% of deepseek-humanized texts fall below P(AI)=0.5
(10.9% below 0.1). The fooled subset is not random — it is the **abstract style**: of
`humanized-…-abstract` texts 31.1% fall below 0.5 vs 1.5% of `-story` (flag@5%: abstract 19.4%
vs story 80.0%). The fooled examples are citation-dense scientific abstracts — the humanizer
*polishes* them into the same dense register the detector already finds plausible for AI, so the
rewrite lands in genuinely ambiguous territory rather than in "messy human" territory. All 8 labs
behave alike (mean P(AI) 0.82–0.91). Human-side behavior is much better than Phase 1: champion
flags 0.3–0.5% of these corpora's humans @1% FPR (Phase 1: 13.1–13.4%).

## Probe 2 — Length dependence

Spearman ρ(P(AI), word count) on pooled frozen eval: human **−0.098** (Phase 1 −0.077), AI
**−0.027** (Phase 1 +0.045). Length-matched human/AI pairs (±10% words, 5,714 pairs, mean 248 vs
246 words): AUC **0.933** vs 0.939 full eval — a 0.6-point dip, no collapse.

**Still not reading length.** If anything the long-text tail is where it is *weakest*
(see per-length FPR under calibration), the opposite of a length shortcut.

## Probe 3 — Unseen-generator generalization

Per-generator AUC vs all pooled eval humans (n=7,216 humans), recall at the champion's frozen
thresholds. All eval generators are in the champion's training *family* — the register round's
`base_ai`/`chat_ai` rows (gpt2, mpt, mistral, cohere(±chat), gpt3, gpt4, chatgpt, llama-chat,
mpt-chat, davinci, TT_ctrl, TT_gpt2/3, TT_grover) and the phase-1 six chat models were all
trained on; only m4's domain-shifted sub-sets (wikihow_*, arxiv_*, reddit_*) and bloomz are
new domains:

| generator | n | mean P(AI) | AUC | R@1% | R@5% | Phase-1 AUC |
|---|---|---|---|---|---|---|
| mpt-chat | 356 | 0.991 | 0.977 | 39.0% | 91.6% | 0.750 |
| llama-chat | 328 | 0.993 | 0.970 | 12.2% | 88.4% | 0.709 |
| mistral-chat | 356 | 0.990 | 0.967 | 20.2% | 84.3% | 0.713 |
| TT_ctrl | 100 | 0.955 | 0.961 | 42.0% | 83.0% | 0.494 |
| gpt4 (RAID) | 319 | 0.980 | 0.959 | 5.6% | 80.6% | 0.760 |
| chatgpt (pooled) | 1,947 | 0.986 | 0.959 | 2.6% | 79.7% | 0.538 |
| TT_grover_base | 100 | 0.994 | 0.957 | 2.0% | 74.0% | 0.660 |
| TT_gpt3 | 100 | 0.991 | 0.950 | 5.0% | 64.0% | 0.596 |
| TT_gpt2_large | 100 | 0.982 | 0.950 | 5.0% | 67.0% | — |
| mpt (base) | 356 | 0.945 | **0.947** | 42.4% | 69.1% | 0.526 |
| wikihow_chatGPT | 250 | 0.981 | 0.940 | 0.0% | 53.2% | 0.836 |
| gpt3 (RAID) | 326 | 0.953 | 0.930 | 0.6% | 49.4% | 0.649 |
| cohere-chat | 331 | 0.906 | 0.914 | 0.3% | 55.6% | 0.647 |
| mistral (base) | 357 | 0.896 | **0.912** | 13.4% | 53.5% | 0.482 |
| gpt2 (RAID) | 364 | 0.902 | **0.906** | 1.4% | 43.4% | 0.504 |
| TT_gpt2_xl | 100 | 0.889 | 0.903 | 0.0% | 36.0% | — |
| arxiv_davinci | 39 | 0.883 | 0.893 | 0.0% | 28.2% | 0.511 |
| cohere (base) | 334 | 0.842 | **0.871** | 0.3% | 26.3% | 0.587 |
| **wikihow_davinci** | 249 | 0.754 | **0.836** | 0.4% | **20.5%** | — |

Multi-family corpus per-lab recall@5%: 74.5–82.6%, unseen labs (minimax-m3 75.7%,
nemotron-3-ultra 74.5%) inside the seen-lab range — same conclusion as Phase 1: family
familiarity buys little when pipeline/domain are held constant.

**The base-LM blind spot is closed** — gpt2/mpt/mistral-base/CTRL went from AUC 0.48–0.53 to
0.87–0.96 — *but* this is inherited from the register round, which trained directly on those
generators (the pools addition did not touch the AI side). With generators largely
in-distribution, the remaining weak cells are the domain-shifted small sets:
**wikihow_davinci (AUC 0.836, R@5% 20.5%) is the new weakest generator**, then cohere base
(0.871) and arxiv_davinci (0.893). Mean P(AI) is now 0.84–0.99 for *every* generator — the
failure mode moved from "can't see base-LM text" to "confident everywhere, tail recall is thin"
(0–5% recall @1% FPR for most generators; even R@5% is 20–50% on the weak cells).

## Probe 4 — Surface-feature correlation

Spearman ρ(feature, P(AI)) on 3,000 sampled eval AI texts; 5-fold CV R² of a linear model on the
same 11 surface features (identical feature code to the Phase-1 probe):

| detector | strongest surface correlates (ρ) | CV R² |
|---|---|---|
| **pools_b (champion)** | avg_word_len **+0.264**, TTR **+0.247**, digit_rate **−0.241**, newline_rate −0.193, punct_rate −0.186, stopword_rate −0.072 | **0.0118** |
| distilbert_phase1 | stopword_rate −0.200, newline_rate +0.174 | 0.022 |
| tfidf_phase1_combined | stopword_rate −0.494, exclaim +0.273 | 0.328 |

Surface features now explain **~1.2%** of the score's variance (Phase 1: 2.2%). The internal
profile shifted: Phase 1's dominant correlate was *low stopword rate* ("too clean, low-function-word
prose"); the champion instead prefers *longer average words and higher type–token ratio* (lexical
sophistication) and *less punctuation per word* — still a "polished vs messy" register axis, but a
different slice of it. The single-register cue no longer dominates; nothing explains the score.

## Probe 5 — Attribution (gradient × input)

50 correct AI predictions (P(AI) ≥ 0.5) from the pooled frozen eval, |grad·input| per word,
top-10 per doc, words with n ≥ 3 ranked by mean attribution:

Top-30: `( ) the - is and ' . make also of are how that in to , has here it they s i many a ] this disasters as`

**7/30 punctuation/formatting tokens, 1 content word ("disasters" — a howto-genre topic word),
the remaining ~22 function/auxiliary/coprera words** (the, is, and, of, are, that, in, to, has,
it, they, i, a, this, as, how, here, many, also…). Phase 1's top-30 was 6 punctuation + 24
function + 0 content. The profile is essentially unchanged: **the model's evidence still lives in
function-word/punctuation texture, not in any content signal** — none of the humanizer's hedging
tells and no topic words carry weight.

## The calibration problem

Demonstrated on the champion + the three sibling arms (a / b-matched / c), all local.

**Saturation is real.** On frozen eval humans: 10.3% score >0.99, 1.7% score >0.999, the 99th
percentile is 0.99918 and the maximum is **0.99944** — the 1%-FPR threshold (0.99920) sits
0.00002 above the 99th percentile and 0.00024 below the model's maximum human score, i.e. in the
last 0.06% of the score range.

**Experiment.** Held-out calibration split, never the frozen evals: 6,000 pools-human passages
(1,000/register) that survived the builder's dedup against frozen evals/Combined/phase1/register
AND were not sampled into any training arm (11,567 pool passages excluded as trained-on), plus
2,497 Combined_Dataset test-half AI rows (3 rows removed for shingle overlap with frozen evals;
all arms train only on the Combined train half). Per arm: temperature scaling (1 param, NLL on
split logits) and isotonic regression (sklearn) fitted on this split; thresholds picked on the
split humans at 1%/5% FPR, then applied to the frozen eval.

| arm | T (temp-scaling) | split NLL raw → T → isotonic | split-picked raw thr@1% | realized FPR@1% on frozen eval (raw = temp) | isotonic realized |
|---|---|---|---|---|---|
| a | 2.43 | 0.579 → 0.408 → 0.119 | 0.99838 | 3.2% | 3.4% |
| **b (champion)** | **1.52** | 0.143 → 0.122 → 0.044 | 0.99276 | **9.2%** | 11.9% |
| b-matched | 1.41 | 0.145 → 0.130 → 0.037 | 0.99233 | 10.4% | 11.3% |
| c | 1.40 | 0.111 → 0.099 → 0.039 | 0.98944 | 10.6% | 11.8% |

**Findings (including an honest negative):**

1. **Monotone post-hoc calibration cannot fix FPR behavior.** Temperature scaling is strictly
   monotone and thresholds are picked at a quantile, so the operating characteristics are
   *provably* invariant: realized FPR/recall at quantile-picked thresholds are identical raw vs
   temperature (they differ only under isotonic's ties: 9.2% → 11.9%). Per-length-bin FPR is
   equally unchanged (champion @5%: <200 words 5.5%, 200–400 6.0%, >400 1.7% at the operational
   thresholds — long humans under-flagged because max_len 320 truncation thins the long tail).
2. **The calibration split does not transfer.** Thresholds picked on pools-leftover humans
   overshoot nominal FPR on frozen eval humans by 3–10×, *differently per arm* (raw split-picked
   thr@1% ranges 0.9894–0.9984 across arms — wider than the frozen-picked spread
   0.9989–0.9994). The pools-leftover human distribution is simply not register-matched to the
   frozen eval humans, so no calibrator fit on it stabilizes thresholds either.
3. **What calibration does fix is reported confidence.** The model is overconfident
   (T = 1.5 for the champion; T = 1.4–2.4 across arms) and NLL on the split improves 15–70%
   (champion 0.143 → 0.122 with T, → 0.044 with isotonic).

**Recommendation.** Adopt three things, in order of value: (1) pick and store deployment
thresholds in **logit (log-odds) space** — champion thr@1% = logit 7.13, thr@5% = 6.16 — where
retrain-to-retrain differences are readable (frozen-picked @1% logits: a 6.80, b 7.11, b-matched
6.79, c 7.42) instead of invisible at the 0.999–1.000 ceiling; (2) treat **temperature scaling
(T ≈ 1.5, refit per model on held-out data)** as a reporting-layer fix for user-facing confidence
only; (3) if cross-retrain threshold stability actually matters, fix it at **training time**
(label smoothing / confidence penalty to unsaturate the human tail) — no post-hoc monotone map
can, and the split-transfer failure shows the real problem is that no held-out human set is
register-matched to the eval distribution. Fixed-FPR cross-arm comparisons should stay
round-internal (same eval code, same day), as the pools round already concluded.

## Verdict

**(d) A mix, still dominated by (b) register prior — genuinely closer to AI-ness than Phase 1,
and no longer surface-artifact-driven.**

- **Register prior (dominant):** attribution still fires on function-word/punctuation texture
  (21–22 function + 7 punctuation tokens, 1 content word in the top-30); surface features explain
  1.2% of variance; the strongest correlates are lexical-sophistication axes (avg word length,
  TTR) — a "polished vs messy" register axis, now pointing at vocabulary texture rather than
  Phase 1's "low stopword" cleanliness cue.
- **Genuine distributional AI-ness (real but partial):** the humanizer now *moves* the score in
  the right direction (paired Δ −0.075/−0.085, AUC 0.41 vs Phase 1's coin-flip 0.52), and 16% of
  humanized abstracts cross below 0.5 — evidence the model reads something the humanizer partially
  disrupts. But the median humanized text still scores 0.998, so what survives the rewrite carries
  most of the weight.
- **Surface artifacts (negligible):** less explanatory than ever (1.2% CV R²), and length plays no
  role (length-matched AUC 0.933 vs 0.939).
- **What changed vs Phase 1:** base-LM blindness closed (0.48–0.53 → 0.87–0.96, inherited from the
  register round's training data, not the pools), human-side flag rates on shifted corpora dropped
  from ~13% to <1% @1% FPR, pooled AUC 0.615 → 0.936–0.939. The residual wall is now the **thin
  recall tail on register-matched AI at fixed low FPR** (0–5% @1%, 20–50% @5% on the weakest
  generators, wikihow_davinci the new floor) plus saturation/miscalibration (T ≈ 1.5). No *new*
  wall appeared: the champion is a sharper, better-behaved version of the same register prior, with
  a humanizer-partially-effective middle band where abstract-style humanized AI escapes it.

## Reproduce

```bash
# champion weights: copy models/pools_b from the pools-integrated worktree (local-only)
.venv/bin/python scripts/probe_score.py pools_b          # ~50 min CPU, all probe corpora
.venv/bin/python scripts/probe_analysis.py pools_b       # probes 1–4
.venv/bin/python scripts/probe5_attribution.py pools_b   # probe 5
.venv/bin/python scripts/probe_calibration.py            # calibration section (~3.5 h CPU, 4 arms)
```
