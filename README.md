# LLM eval + small fine-tune: a self-directed demo

A small, reproducible experiment: turn "decision records" (source text, decision, reasoning, verified outcome) into an
[Inspect](https://inspect.aisi.org.uk/) eval with a rubric grader, baseline frontier models with repeated runs,
LoRA fine-tune a small open model on a held-out split, and compare against few-shot prompting.

This is a self-directed portfolio demo on a public dataset. It is not client work and makes no claim about prior engagements.
I designed the experiment (data, split and leakage rules, scorers, statistics) and directed the build with AI coding agents (Claude Code); every number comes from a logged run that can be re-run with the commands below.
Read [WRITEUP.md](WRITEUP.md) first (plain-English summary on top, results, limitations).

## Data
- Source: LexGLUE ECtHR tasks A and B, Hugging Face `coastalcph/lex_glue`, **CC BY 4.0** (court texts are public documents of the European Court of Human Rights).
- Record = facts of one ECtHR case + "the applicant complains under Article X" -> did the Court find a violation? (`violation` / `no_violation`, verified against the judgment).
- 90 records (45/45 balanced), **70 train / 20 test**, seed 42. Facts limited to 1.5k-4k characters so CPU fine-tuning is feasible.
- Schema (`data/*.jsonl`): `id, case_id, source_text, article, article_name, alleged_articles, decision, outcome, reasoning` (+ `silver_reasoning` on train).
  The source has no judgment reasoning, so gold `reasoning` is null. Train rows carry a clearly-labelled **silver** rationale written by Claude Haiku
  *knowing the verified outcome* (used only as training target / few-shot demo, never on test, never treated as ground truth).
- **Leakage guards** (`src/build_dataset.py`, audit in `results/split_audit.json`): one record per case (no case in both splits); near-duplicate
  clustering (5-gram Jaccard >= 0.35, one case kept per cluster); fixed-seed stratified split; audited max train-test similarity 0.086. Test items are never used
  for few-shot demos, rationale generation, or training.

## Reproduce (one command per step)
Python 3.12; CPU is enough. `export ANTHROPIC_API_KEY=...` (used for API models, rationales and the rubric grader). Exact versions used: inspect-ai 0.3.294, torch 2.15.0, transformers 5.25.1, peft 0.22.0, anthropic 2.16.0.
```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python src/build_dataset.py        # 1. dataset + split + leakage audit   (data/*.jsonl are also committed)
python src/gen_rationales.py       # 2. silver rationales for TRAIN only
bash scripts/run_baselines.sh      # 3. Inspect: 3 Claude models x {0-shot, 4-shot}, 5 epochs each
bash scripts/run_finetune.sh       # 4. LoRA on train split (~70 min on 4 CPU cores)
bash scripts/run_local_eval.sh     # 5. Qwen base vs LoRA vs base 2-shot, same task + scorers
python src/analyze.py              # 6. tables -> results/results.md, results.json
```
The Inspect task is `src/ecthr_eval.py` (`inspect eval src/ecthr_eval.py --model <m> -T shots=4 --epochs 5`).
Scorers: `decision_exact` (parsed DECISION equals verified outcome) and `rubric_grader` (Claude Haiku 4.5 scores the reasoning 0/1 on 4 criteria: grounded in facts,
names the relevant legal question, consistent with its decision, no fabricated facts; the grader never sees the gold label).
Note: current Claude models reject a `temperature` setting, so API runs use default sampling; repeated epochs capture the resulting variance.

## Layout
`src/` code, `scripts/` one-command steps, `data/` train/test JSONL, `results/` tables + JSON + audit + fine-tune loss log. Model weights, adapters and raw downloads are git-ignored.
Inspect `.eval` logs are kept out of git (re-create with the scripts).
