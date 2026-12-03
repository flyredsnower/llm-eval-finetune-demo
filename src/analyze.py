"""Aggregate all Inspect logs in logs/ into results/results.json + results/results.md.

Per run we report two kinds of uncertainty (they answer different questions):
  * epoch SD   - how much the SAME model's score moves between repeated runs (sampling noise)
  * item 95% CI - bootstrap over the 20 test items (how much a different 20-case test set could change it)
The item CI is the honest one for "is A better than B?" with such a small test set.
Also reports a paired bootstrap difference vs. a reference run.
"""
import glob, json, sys
from pathlib import Path
import numpy as np
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)
# $ per million tokens (input, output) -- list prices used only for the cost estimate
PRICE = {"claude-haiku-4-5": (1, 5), "claude-sonnet-4-6": (3, 15), "claude-sonnet-5-5": (3, 15)}

def label(model, shots, logdir):
    if "local_lora" in logdir: return "Qwen2.5-0.5B + LoRA (fine-tuned)", "0-shot"
    short = model.split("/")[-1]
    if "Qwen2.5-0.5B" in model and "qwen05b_lora" not in model: short = "Qwen2.5-0.5B base"
    return short, f"{shots}-shot"

runs = {}
for d in sorted(glob.glob(str(ROOT / "logs" / "*"))):
    for f in glob.glob(d + "/*.eval"):
        log = read_eval_log(f)
        if log.status != "success": print("skip", f, log.status); continue
        shots = log.eval.task_args.get("shots", 0)
        name, sh = label(log.eval.model, shots, Path(d).name)
        per = {}   # (item, epoch) -> scores
        for s in log.samples:
            per[(s.id, s.epoch)] = (s.scores["decision_exact"].value, s.scores["rubric_grader"].value,
                                    s.scores["decision_exact"].answer)
        items = sorted({k[0] for k in per}); eps = sorted({k[1] for k in per})
        acc = np.array([[per[(i, e)][0] for e in eps] for i in items])    # items x epochs
        rub = np.array([[per[(i, e)][1] for e in eps] for i in items])
        unparsed = sum(v[2] == "UNPARSED" for v in per.values())
        usage = {m: (u.input_tokens + (u.input_tokens_cache_write or 0) + (u.input_tokens_cache_read or 0) * 0.1,
                     u.output_tokens) for m, u in (log.stats.model_usage or {}).items()}
        cost = sum(PRICE[m.split("/")[-1]][0] * a / 1e6 + PRICE[m.split("/")[-1]][1] * b / 1e6
                   for m, (a, b) in usage.items() if m.split("/")[-1] in PRICE)
        vr = sum(v[2] == 'violation' for v in per.values()) / len(per)
        runs[(name, sh)] = dict(vr=vr, acc=acc, rub=rub, unparsed=unparsed, cost=cost, n_epochs=len(eps), items=items)

def summarize(m):
    ep = m.mean(0); item = m.mean(1)
    boots = [item[rng.integers(0, len(item), len(item))].mean() for _ in range(10000)]
    return dict(mean=float(m.mean()), epoch_sd=float(ep.std(ddof=1)) if len(ep) > 1 else None,
                ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)))

order = lambda k: (0 if "Qwen" not in k[0] else 1, k[0], int(k[1][0]))
keys = sorted(runs, key=order)
out = {"rows": []}
for k in keys:
    r = runs[k]
    out["rows"].append(dict(model=k[0], setting=k[1], epochs=r["n_epochs"], n_items=len(r["items"]),
        decision_accuracy=summarize(r["acc"]), rubric_score=summarize(r["rub"]),
        unparsed_outputs=int(r["unparsed"]), predicted_violation_rate=round(r["vr"], 3), est_api_cost_usd=round(r["cost"], 3)))
# paired item-level bootstrap differences
def diff(a, b, field):
    x = runs[a][field].mean(1) - runs[b][field].mean(1)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)]
    return dict(a=" / ".join(a), b=" / ".join(b), metric=field, mean_diff=float(x.mean()),
                ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)))
pairs = [(("Qwen2.5-0.5B + LoRA (fine-tuned)", "0-shot"), ("Qwen2.5-0.5B base", "0-shot")),
         (("Qwen2.5-0.5B base", "2-shot"), ("Qwen2.5-0.5B base", "0-shot")),
         (("claude-sonnet-4-6", "0-shot"), ("claude-haiku-4-5", "0-shot")),
         (("claude-haiku-4-5", "4-shot"), ("claude-haiku-4-5", "0-shot")),
         (("claude-sonnet-4-6", "4-shot"), ("claude-sonnet-4-6", "0-shot")),
         (("claude-sonnet-5-5", "4-shot"), ("claude-sonnet-5-5", "0-shot")),
         (("claude-sonnet-5-5", "0-shot"), ("claude-sonnet-4-6", "0-shot"))]
out["paired_differences"] = [diff(a, b, f) for a, b in pairs if a in runs and b in runs for f in ["acc", "rub"]]
out["majority_baseline_accuracy"] = 0.5
with open(ROOT / "results" / "results.json", "w", newline="\n") as f: json.dump(out, f, indent=1); f.write("\n")

pc = lambda s: f"{s['mean']*100:.1f}% (SD {s['epoch_sd']*100:.1f}; CI {s['ci_lo']*100:.0f}-{s['ci_hi']*100:.0f})" if s["epoch_sd"] is not None else f"{s['mean']*100:.1f}% (CI {s['ci_lo']*100:.0f}-{s['ci_hi']*100:.0f})"
md = ["| Model | Setting | Epochs | Decision accuracy (mean; epoch SD; 95% item-bootstrap CI) | Rubric score /4 as % | Unparsed (of N) | Predicts 'violation' | Est. API $ |",
      "|---|---|---|---|---|---|---|---|"]
for r in out["rows"]:
    md.append(f"| {r['model']} | {r['setting']} | {r['epochs']} | {pc(r['decision_accuracy'])} | {pc(r['rubric_score'])} | {r['unparsed_outputs']}/{r['epochs']*r['n_items']} | {r['predicted_violation_rate']*100:.0f}% | {r['est_api_cost_usd']} |")
md += ["", "Paired differences (A minus B, item-level bootstrap 95% CI):", "",
       "| A | B | Metric | Diff | 95% CI |", "|---|---|---|---|---|"]
for d in out["paired_differences"]:
    md.append(f"| {d['a']} | {d['b']} | {'decision acc' if d['metric']=='acc' else 'rubric'} | {d['mean_diff']*100:+.1f} pts | [{d['ci_lo']*100:+.1f}, {d['ci_hi']*100:+.1f}] |")
md.append(f"\nMajority-class baseline accuracy: 50.0% (test set is 10 violation / 10 no_violation).")
(ROOT / "results" / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
print("\n".join(md))
