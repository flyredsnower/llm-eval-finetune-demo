"""LoRA fine-tune Qwen2.5-0.5B-Instruct on the TRAIN split only (CPU, fp32), then merge for evaluation.

Plain PEFT + a minimal training loop (transformers/trl APIs move fast; this keeps it reproducible).
Target text = "DECISION: <verified outcome>\nREASONING: <silver rationale>", prompt masked from the loss.
"""
import json, math, random, sys, time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import ROOT, SYSTEM, gold_answer, load, user_prompt

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
EPOCHS, GRAD_ACC, LR, SEED = 3, 4, 2e-4, 42
MAX_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else None   # smoke test knob
torch.manual_seed(SEED); random.seed(SEED); torch.set_num_threads(4)

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

def encode(rec):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(rec)}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ai = tok(gold_answer(rec) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return torch.tensor([pi + ai]), torch.tensor([[-100] * len(pi) + ai])

data = [encode(r) for r in load("train")]
print("train examples:", len(data), "max tokens:", max(x.shape[1] for x, _ in data), flush=True)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
total = EPOCHS * math.ceil(len(data) / GRAD_ACC)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 3) * 0.5 * (1 + math.cos(math.pi * s / total)))
model.train(); log = []; t0 = time.time(); step = 0
for ep in range(EPOCHS):
    random.shuffle(data); run = 0.0
    for i, (x, y) in enumerate(data):
        loss = model(input_ids=x, labels=y).loss
        (loss / GRAD_ACC).backward(); run += loss.item()
        if (i + 1) % GRAD_ACC == 0 or i + 1 == len(data):
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            log.append(dict(epoch=ep + 1, step=step, loss=run / GRAD_ACC, elapsed_s=round(time.time() - t0)))
            print(log[-1], flush=True); run = 0.0
            if MAX_STEPS and step >= MAX_STEPS: break
    if MAX_STEPS and step >= MAX_STEPS: break
secs = round(time.time() - t0)
out = ROOT / "adapters" / "lora_qwen05b"; out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(out)
if not MAX_STEPS:
    merged = model.merge_and_unload(); mdir = ROOT / "models" / "qwen05b_lora_merged"
    merged.save_pretrained(mdir); tok.save_pretrained(mdir)
    cfg = dict(base=BASE, epochs=EPOCHS, grad_acc=GRAD_ACC, lr=LR, seed=SEED, lora_r=16, lora_alpha=32,
               train_examples=len(data), train_seconds=secs, steps=step, losses=log)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "finetune_log.json", "w", newline="\n") as f: json.dump(cfg, f, indent=1)
print("train seconds:", secs)
