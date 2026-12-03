"""Inspect task: predict an ECtHR outcome (violation / no_violation) + give grounded reasoning.

Two scorers:
  decision_exact  - deterministic: parsed DECISION == verified outcome (1/0)
  rubric_grader   - model-graded 4-point rubric on the REASONING (grader never sees the gold label)

Run:  inspect eval src/ecthr_eval.py --model anthropic/claude-haiku-4-5 -T shots=0 --epochs 5
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import Score, Target, mean, stderr, scorer
from inspect_ai.solver import Generate, TaskState, generate, solver
from prompts import SYSTEM, fewshot_examples, gold_answer, load, user_prompt

GRADER_MODEL = "anthropic/claude-haiku-4-5"

RUBRIC = """Score the RESPONSE on four criteria. Each is 0 or 1.
1. grounded: The reasoning cites at least one specific fact that appears in the FACTS (an event, date, authority action, procedural step) rather than only generic statements.
2. legal_issue: The reasoning names the legal question that matters for the stated Convention article (e.g. lawfulness/length of detention for Art. 5, fairness or length of proceedings for Art. 6, severity threshold for Art. 3, proportionality for Art. 8/10/P1-1).
3. consistent: The reasoning logically supports the DECISION the response states (no contradiction, no 'on the other hand' reversal).
4. no_fabrication: The reasoning asserts no facts that are absent from or contradicted by the FACTS.
You are NOT told the real outcome. Do not judge whether the decision is right - only the quality of the reasoning.
Reply with ONLY a JSON object: {"grounded":0|1,"legal_issue":0|1,"consistent":0|1,"no_fabrication":0|1}"""

def parse_decision(text: str):
    m = re.search(r"DECISION:\s*\**\s*(no[_ ]violation|violation)", text, re.I)
    return None if not m else m.group(1).lower().replace(" ", "_")

@solver
def build_messages(shots: int):
    demos = fewshot_examples(shots) if shots else []
    async def solve(state: TaskState, generate_fn: Generate) -> TaskState:
        msgs = [ChatMessageSystem(content=SYSTEM)]
        for d in demos:
            msgs += [ChatMessageUser(content=user_prompt(d)), ChatMessageAssistant(content=gold_answer(d))]
        msgs.append(ChatMessageUser(content=state.input_text))
        state.messages = msgs
        return state
    return solve

@scorer(metrics=[mean(), stderr()])
def decision_exact():
    async def score(state: TaskState, target: Target) -> Score:
        got = parse_decision(state.output.completion)
        return Score(value=float(got == target.text), answer=got or "UNPARSED")
    return score

@scorer(metrics=[mean(), stderr()])
def rubric_grader():
    async def score(state: TaskState, target: Target) -> Score:
        md = state.metadata
        prompt = (f"{RUBRIC}\n\nFACTS:\n{md['source_text']}\n\nARTICLE: {md['article']} ({md['article_name']})\n\n"
                  f"RESPONSE:\n{state.output.completion}")
        out = await get_model(GRADER_MODEL).generate(prompt, config=GenerateConfig(max_tokens=100))
        m = re.search(r"\{.*?\}", out.completion, re.S)
        try:
            j = json.loads(m.group(0)); keys = ["grounded", "legal_issue", "consistent", "no_fabrication"]
            return Score(value=sum(int(bool(j[k])) for k in keys) / 4, answer=json.dumps(j))
        except Exception:
            return Score(value=0.0, answer="GRADER_PARSE_FAIL", explanation=out.completion[:200])
    return score

@task
def ecthr_decision(shots: int = 0, split: str = "test", temperature: float = 1.0, max_tokens: int = 300):
    samples = [Sample(id=r["id"], input=user_prompt(r), target=r["decision"],
                      metadata={k: r[k] for k in ["source_text", "article", "article_name", "case_id"]})
               for r in load(split)]
    return Task(dataset=MemoryDataset(samples, name=f"ecthr_{split}"),
                solver=[build_messages(shots), generate()],
                scorer=[decision_exact(), rubric_grader()],
                config=GenerateConfig(temperature=temperature, max_tokens=max_tokens))
