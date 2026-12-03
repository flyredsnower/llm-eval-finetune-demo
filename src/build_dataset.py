"""Build the decision-record dataset from LexGLUE ECtHR (CC BY 4.0).

One record per court case. Source text = the "facts" section of an ECtHR judgment.
Question = "the applicant alleges a breach of Article X". Verified outcome = whether the
Court actually found a violation of that article.

Leakage guards (all enforced + audited at the end):
  1. one record per case  -> a case can never be in both train and test
  2. near-duplicate clustering (word 5-gram Jaccard >= 0.35) -> keep ONE case per cluster
     (ECtHR has many template-like repeat cases, e.g. length-of-proceedings)
  3. fixed seed split, stratified by outcome
  4. audit: max train-vs-test similarity is written to results/split_audit.json
"""
import json, random, re, sys, itertools
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

SEED = 42
N_PER_CLASS = 45          # 90 records total
N_TEST_PER_CLASS = 10     # 20 test, 70 train
MIN_CH, MAX_CH = 1500, 4000   # facts length window (keeps CPU fine-tuning feasible)
ARTICLES = ["2", "3", "5", "6", "8", "9", "10", "11", "14", "P1-1"]
ART_NAME = {"2": "Right to life", "3": "Prohibition of torture and inhuman or degrading treatment",
            "5": "Right to liberty and security", "6": "Right to a fair trial",
            "8": "Right to respect for private and family life",
            "9": "Freedom of thought, conscience and religion", "10": "Freedom of expression",
            "11": "Freedom of assembly and association", "14": "Prohibition of discrimination",
            "P1-1": "Protection of property (Protocol 1, Article 1)"}
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"; RAW.mkdir(parents=True, exist_ok=True)

def load(cfg, split):
    p = hf_hub_download("coastalcph/lex_glue", f"{cfg}/{split}-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=RAW)
    return pd.read_parquet(p)

rows = []
for split in ["train", "test"]:
    a, b = load("ecthr_a", split), load("ecthr_b", split)
    assert len(a) == len(b) and all(tuple(x) == tuple(y) for x, y in zip(a.text, b.text))
    for i, (ra, rb) in enumerate(zip(a.itertuples(), b.itertuples())):
        facts = "\n".join(ra.text)
        viol = {ARTICLES[k] for k in ra.labels}; alle = {ARTICLES[k] for k in rb.labels}
        if not alle or not viol <= alle or not (MIN_CH <= len(facts) <= MAX_CH):
            continue
        rows.append(dict(src=f"lex_glue/ecthr/{split}/{i}", facts=facts, viol=sorted(viol), alle=sorted(alle)))
print("candidates after filters:", len(rows))

# --- near-duplicate clustering ------------------------------------------------
def shingles(t, n=5):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
def jac(a, b): return len(a & b) / max(1, len(a | b))
sh = [shingles(r["facts"]) for r in rows]
parent = list(range(len(rows)))
def find(x):
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
for i, j in itertools.combinations(range(len(rows)), 2):
    if jac(sh[i], sh[j]) >= 0.35: parent[find(i)] = find(j)
rng = random.Random(SEED)
clusters = {}
for i in range(len(rows)): clusters.setdefault(find(i), []).append(i)
keep = [rng.choice(m) for m in clusters.values()]
print("clusters/kept after dedupe:", len(keep))

# --- one (case, article) record per case --------------------------------------
recs = []
for i in keep:
    r = rows[i]; no_v = [a for a in r["alle"] if a not in r["viol"]]
    opts = []
    if r["viol"]: opts.append(("violation", rng.choice(r["viol"])))
    if no_v: opts.append(("no_violation", rng.choice(no_v)))
    out, art = rng.choice(opts)
    recs.append(dict(case_id=r["src"], source_text=r["facts"], article=art,
                     article_name=ART_NAME[art], alleged_articles=r["alle"],
                     decision=out, outcome=out, _i=i))
rng.shuffle(recs)
chosen, per_art = [], {}
for out in ["violation", "no_violation"]:
    n = 0
    for r in recs:
        if r["decision"] != out or per_art.get((out, r["article"]), 0) >= 15: continue
        chosen.append(r); per_art[(out, r["article"])] = per_art.get((out, r["article"]), 0) + 1; n += 1
        if n == N_PER_CLASS: break
    assert n == N_PER_CLASS, (out, n)
test, train = [], []
for out in ["violation", "no_violation"]:
    grp = [r for r in chosen if r["decision"] == out]
    test += grp[:N_TEST_PER_CLASS]; train += grp[N_TEST_PER_CLASS:]
rng.shuffle(train); rng.shuffle(test)
for k, r in enumerate(train): r["id"] = f"tr{k:03d}"
for k, r in enumerate(test): r["id"] = f"te{k:03d}"
# The source dataset has no judgment reasoning, so gold reasoning is null here;
# train rows get a clearly-labelled *silver* rationale later (src/gen_rationales.py).
for r in train + test:
    r["reasoning"] = None
    r["split"] = "train" if r["id"].startswith("tr") else "test"

# --- leakage audit ----------------------------------------------------------------
mx = 0.0; worst = None
for t in test:
    for tr in train:
        s = jac(sh[t["_i"]], sh[tr["_i"]])
        if s > mx: mx, worst = s, (t["id"], tr["id"])
audit = dict(seed=SEED, n_train=len(train), n_test=len(test),
             case_overlap=len({r["case_id"] for r in train} & {r["case_id"] for r in test}),
             max_train_test_5gram_jaccard=round(mx, 4), worst_pair=worst,
             dedupe_threshold=0.35, candidates=len(rows), clusters=len(clusters),
             test_decisions={k: sum(r["decision"] == k for r in test) for k in ["violation", "no_violation"]},
             train_decisions={k: sum(r["decision"] == k for r in train) for k in ["violation", "no_violation"]},
             test_articles={a: sum(r["article"] == a for r in test) for a in ARTICLES},
             train_articles={a: sum(r["article"] == a for r in train) for a in ARTICLES})
assert audit["case_overlap"] == 0 and mx < 0.35, audit
(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results" / "split_audit.json", "w", newline="\n") as f: json.dump(audit, f, indent=2); f.write("\n")
for name, data in [("train", train), ("test", test)]:
    with open(ROOT / "data" / f"{name}.jsonl", "w", newline="\n", encoding="utf-8") as f:
        for r in data:
            r = {k: v for k, v in r.items() if k != "_i"}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(audit, indent=1))
