| Model | Setting | Epochs | Decision accuracy (mean; epoch SD; 95% item-bootstrap CI) | Rubric score /4 as % | Unparsed (of N) | Predicts 'violation' | Est. API $ |
|---|---|---|---|---|---|---|---|
| claude-haiku-4-5 | 0-shot | 5 | 57.0% (SD 4.5; CI 36-77) | 83.2% (SD 1.9; CI 79-88) | 0/100 | 73% | 0.316 |
| claude-haiku-4-5 | 4-shot | 5 | 50.0% (SD 0.0; CI 30-70) | 79.8% (SD 2.1; CI 74-85) | 0/100 | 70% | 0.589 |
| claude-sonnet-4-6 | 0-shot | 5 | 75.0% (SD 0.0; CI 55-95) | 81.8% (SD 1.4; CI 78-86) | 0/100 | 65% | 0.563 |
| claude-sonnet-4-6 | 4-shot | 5 | 73.0% (SD 2.7; CI 53-90) | 81.5% (SD 4.3; CI 77-86) | 0/100 | 73% | 0.504 |
| claude-sonnet-5-5 | 0-shot | 5 | 70.0% (SD 3.5; CI 50-89) | 79.8% (SD 5.1; CI 74-86) | 17/100 | 63% | 0.622 |
| claude-sonnet-5-5 | 4-shot | 5 | 69.0% (SD 5.5; CI 49-88) | 81.2% (SD 1.8; CI 75-87) | 16/100 | 65% | 0.873 |
| Qwen2.5-0.5B + LoRA (fine-tuned) | 0-shot | 3 | 63.3% (SD 12.6; CI 50-77) | 40.4% (SD 3.1; CI 35-46) | 0/60 | 53% | 0.097 |
| Qwen2.5-0.5B base | 0-shot | 3 | 36.7% (SD 2.9; CI 23-50) | 36.7% (SD 3.8; CI 31-42) | 8/60 | 33% | 0.099 |

Paired differences (A minus B, item-level bootstrap 95% CI):

| A | B | Metric | Diff | 95% CI |
|---|---|---|---|---|
| Qwen2.5-0.5B + LoRA (fine-tuned) / 0-shot | Qwen2.5-0.5B base / 0-shot | decision acc | +26.7 pts | [+8.3, +43.3] |
| Qwen2.5-0.5B + LoRA (fine-tuned) / 0-shot | Qwen2.5-0.5B base / 0-shot | rubric | +3.8 pts | [-2.5, +10.0] |
| claude-sonnet-4-6 / 0-shot | claude-haiku-4-5 / 0-shot | decision acc | +18.0 pts | [+4.0, +35.0] |
| claude-sonnet-4-6 / 0-shot | claude-haiku-4-5 / 0-shot | rubric | -1.5 pts | [-6.8, +3.8] |
| claude-haiku-4-5 / 4-shot | claude-haiku-4-5 / 0-shot | decision acc | -7.0 pts | [-20.0, +2.0] |
| claude-haiku-4-5 / 4-shot | claude-haiku-4-5 / 0-shot | rubric | -3.5 pts | [-8.5, +1.0] |
| claude-sonnet-4-6 / 4-shot | claude-sonnet-4-6 / 0-shot | decision acc | -2.0 pts | [-15.0, +9.0] |
| claude-sonnet-4-6 / 4-shot | claude-sonnet-4-6 / 0-shot | rubric | -0.3 pts | [-5.2, +4.5] |
| claude-sonnet-5-5 / 4-shot | claude-sonnet-5-5 / 0-shot | decision acc | -1.0 pts | [-3.0, +0.0] |
| claude-sonnet-5-5 / 4-shot | claude-sonnet-5-5 / 0-shot | rubric | +1.5 pts | [-3.3, +6.0] |
| claude-sonnet-5-5 / 0-shot | claude-sonnet-4-6 / 0-shot | decision acc | -5.0 pts | [-21.0, +10.0] |
| claude-sonnet-5-5 / 0-shot | claude-sonnet-4-6 / 0-shot | rubric | -2.0 pts | [-8.0, +3.8] |

Majority-class baseline accuracy: 50.0% (test set is 10 violation / 10 no_violation).
