# Writeup: LLM eval + small fine-tune on court-decision records

## Plain-English summary
I took 90 real European Court of Human Rights cases. For each one the question is "did the Court find a rights violation on this article?",
and the true answer is known. I built a repeatable test for this (70 cases to learn from, 20 sealed away for testing), then asked three Claude models,
each several times, with and without worked examples in the prompt. I also trained a tiny open model on the 70 cases and measured it on the 20 sealed ones.

What I can honestly say: the larger Claude models beat coin-flipping on this task, the smallest one barely did, and giving examples in the prompt did **not** help.
What I cannot say: with only 20 test cases, the uncertainty is about +/-20 percentage points, so most differences between setups are **not** statistically distinguishable.
The value of this repo is the method (clean split, repeated runs, honest error bars), not the headline numbers.

## Method
- **Data**: LexGLUE ECtHR (CC BY 4.0). 90 balanced records, 70 train / 20 test, seed 42. Leakage guards: one record per case, near-duplicate cases removed (5-gram Jaccard 0.35), test items never used anywhere upstream; max train-test overlap measured at 0.086 (`results/split_audit.json`).
- **Eval** (Inspect): the model gets the facts and one article, must answer `DECISION:` + 2-4 sentences of reasoning. Scorer 1: exact match to the verified outcome. Scorer 2: rubric grader (Claude Haiku 4.5), four yes/no criteria on the reasoning, shown in README. The grader does not see the gold answer, so it measures reasoning quality, not correctness. Grader and one model under test are the same family (Haiku), a known self-preference risk; I did not validate the grader against human labels.
- **Variance**: every config run 5 times (epochs). I report (a) SD across the 5 runs = model sampling noise, and (b) a 95% bootstrap CI over the 20 test items = test-set noise. (b) is the one that matters for comparisons.
- **Few-shot**: 4 train examples (2+2, shortest facts, fixed) with their silver rationales as prior chat turns, same 20 test items.
- **Fine-tune**: LoRA (r=16, alpha=16x2, all linear layers; 8.8M trainable of 503M params) on Qwen2.5-0.5B-Instruct, train split only, 3 epochs, effective batch 4, lr 2e-4, fp32 on 4 CPU cores. Target = decision + silver rationale. Finished: 54 steps, 4,209 s (70 min); loss fell from ~2.0 to ~1.0 (`results/finetune_log.json`).

## Results (20 held-out cases; majority-class baseline = 50%)
| Model | Setting | Runs | Decision accuracy (mean; SD across runs; 95% item CI) | Rubric score (mean; CI) | Unparsed |
|---|---|---|---|---|---|
| claude-haiku-4-5 | 0-shot | 5 | 57.0% (SD 4.5; CI 36-77) | 83.2% (79-88) | 0/100 |
| claude-haiku-4-5 | 4-shot | 5 | 50.0% (SD 0.0; CI 30-70) | 79.8% (74-85) | 0/100 |
| claude-sonnet-4-6 | 0-shot | 5 | 75.0% (SD 0.0; CI 55-95) | 81.8% (78-86) | 0/100 |
| claude-sonnet-4-6 | 4-shot | 5 | 73.0% (SD 2.7; CI 53-90) | 81.5% (77-86) | 0/100 |
| claude-sonnet-5-5 | 0-shot | 5 | 70.0% (SD 3.5; CI 50-89) | 79.8% (74-86) | 17/100 |
| claude-sonnet-5-5 | 4-shot | 5 | 69.0% (SD 5.5; CI 49-88) | 81.2% (75-87) | 16/100 |
| Qwen2.5-0.5B base | 0-shot | 3 | 36.7% (SD 2.9; CI 23-50) | 36.7% (31-42) | 8/60 |
| Qwen2.5-0.5B + LoRA | 0-shot | 3 | 63.3% (SD 12.6; CI 50-77) | 40.4% (35-46) | 0/60 |
| Qwen2.5-0.5B base | 2-shot | - | *eval still running on the VM when this commit was made; not reported* | | |

Full table with paired differences: `results/results.md`. Key paired comparisons (item-level bootstrap): Sonnet 4.6 vs Haiku (0-shot) +18 pts accuracy, CI [+4, +35] - the only difference that clearly excludes zero;
4-shot vs 0-shot is -7 [-20, +2] (Haiku), -2 [-15, +9] (Sonnet 4.6), -1 [-3, 0] (Sonnet 5.5): no sign that few-shot helped.

Observations worth knowing:
- Every model over-predicts "violation" (63-73% of answers vs 50% true), because most ECtHR cases end in violations in the models' prior. Haiku 4-shot sits at exactly 50% in all five runs, i.e. no skill above the base rate.
- **claude-sonnet-5-5 left 17/100 (0-shot) and 16/100 (4-shot) outputs unparsed.** I inspected one: instead of following the format it identified the real case from memory ("closely matches ... Siałkowska v. Poland (2007)") and ran past the 300-token limit before writing `DECISION:`. Unparsed outputs count as wrong in the table, so accuracy among the answers that did parse is higher (0-shot: 70 correct of 83 parsed, about 84%). I did not re-run with a larger limit. This also hints at **training-data contamination**: ECtHR judgments are public and likely seen in pre-training, so these numbers may overstate real-world skill on unseen decisions.
- Rubric scores sit at ~80-83% for all models and do not separate them; the rubric is a reasoning-hygiene check, not a correctness measure.
- Estimated API spend for all runs about $3.5 plus <$0.5 for rationales, smoke tests and local-eval grading (list prices, from logged token counts).

## Fine-tuning result
Same 20 held-out cases, same scorers, 3 sampled runs each (temperature 0.7). The LoRA model scored **63.3%** vs **36.7%** for the base model: +26.7 points, paired item-bootstrap 95% CI [+8.3, +43.3], which excludes zero. Rubric score: +3.8 points, CI [-2.5, +10.0], not distinguishable from zero.

How to read this: the base 0.5B model is *below* coin-flip partly because it often breaks the output format (8/60 unparsed) and leans toward no_violation (it says violation only 33% of the time); LoRA mostly fixed the format (0/60 unparsed) and pushed predictions toward 'violation' (53%). So a good part of the gain is learning the answer format and the label base rate, not legal understanding. The LoRA model's result also swings a lot between its own 3 runs (SD 12.6 points), is a single training run with one seed, and at 63% its CI (50-77) still includes 50% and overlaps Claude Haiku 0-shot (57%). It does not match Sonnet 4.6 (75%), though the gap is not statistically established either.

## Limitations (please read)
1. **n = 20 test items.** 95% CIs are about +/-20 points. Only the Sonnet 4.6 vs Haiku gap is clearly outside noise. Do not read rankings between neighbouring rows as real.
2. A 0.5B model fine-tuned on 70 examples cannot be expected to learn legal judgment; any change should be treated as anecdotal, from a single training run and single seed.
3. No gold reasoning exists in the source; train rationales are model-written with knowledge of the answer (rationalisation). The rubric grades plausibility, not truth, and is unvalidated against humans.
4. Possible pre-training contamination for frontier models (see Sonnet 5.5 observation).
5. Task framing is narrower than a real client's: the facts are the only input, the article is given, and the label comes from `alleged vs violated` metadata. Facts were truncated to 4,000 characters (shorter cases only), which biases toward simpler cases.
6. API sampling temperature could not be set (rejected by current models), so variance reflects default sampling.
7. Same-family grader (Haiku grades Haiku) risks self-preference.

## What I would do with a real client set (~60 records)
Same pipeline; split by entity/matter, add a human-labelled calibration set for the grader, use a stronger/different-family grader, run >=10 epochs, and report paired CIs. With ~15-20 test items the honest deliverable is "directionally better/worse", not a ranking.
