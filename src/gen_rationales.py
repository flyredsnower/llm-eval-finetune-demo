"""Write a short SILVER rationale for each TRAIN record (never test).

The source dataset has outcomes but no judgment reasoning. So we ask claude-haiku-4-5 to write a
short rationale that is consistent with the already-verified outcome and grounded only in the facts.
This is rationalisation (it knows the answer), so these rationales are training targets / few-shot
demos only -- they are NOT treated as ground truth reasoning and are never used on the test split.
"""
import json, re, anthropic
from prompts import ROOT, load

client = anthropic.Anthropic()
train = load("train")
for r in train:
    if r.get("silver_reasoning"): continue
    p = (f"FACTS OF THE CASE:\n{r['source_text']}\n\nThe applicant complained under Article {r['article']} "
         f"({r['article_name']}). The Court's verified outcome: {r['decision'].replace('_', ' ')}.\n\n"
         "Write 2-3 sentences of reasoning that explain this outcome, using only details present in the "
         "facts above. Do not invent facts, do not cite case law, do not mention that you were told the outcome. "
         "Output the reasoning text only.")
    m = client.messages.create(model="claude-haiku-4-5", max_tokens=250,
                               messages=[{"role": "user", "content": p}])
    t = " ".join(m.content[0].text.split())
    r["silver_reasoning"] = re.sub(r"^(#+\s*)?((Court )?Reasoning:?)\s*", "", t, flags=re.I)  # strip stray heading
with open(ROOT / "data" / "train.jsonl", "w", newline="\n", encoding="utf-8") as f:
    for r in train: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("done", sum(bool(r.get("silver_reasoning")) for r in train), "rationales")
