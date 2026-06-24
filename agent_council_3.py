"""CouncilAgent — capability-routed multi-LLM council for MLRC-Bench.

All agents are served by a local Ollama instance (OpenAI-compatible API at
localhost:11434/v1).  No cloud auth, no camel-ai — the openai client talks
directly to Ollama with a dummy key.

THOUGHT ANCHOR SYSTEM
    The ThoughtAnchor is a structured reasoning ledger that accumulates across
    the refinement loop.  Each entry records:
      - what hypothesis was tested and why
      - what the observed outcome was
      - what the agent concluded (keep / reject / pivot)
    This ledger is injected into every LLM prompt so the models never lose
    context about what has already been tried.  It prevents:
      - circular reasoning (re-proposing a rejected approach)
      - reasoning drift (forgetting why a direction was abandoned)
      - anchoring bias (over-committing to the first approach)
    AnchorBreak's convergence detector reads the same ledger to decide when
    to trigger a counter-hypothesis.

GPU layout (4× A100, adjust to taste):
  GPU 0-2  Ollama model server  (CUDA_VISIBLE_DEVICES=0,1,2 ollama serve)
  GPU 3    python main.py       (CUDA_VISIBLE_DEVICES=3 set by start_council.sh)

SETUP
    1. Install Ollama          https://ollama.com
    2. Pull the models:
         ollama pull gemma4:26b
         ollama pull qwen3:32b
         ollama pull ministral-3:14b
         ollama pull llama3.2-vision:11b
    3. Install Python deps (from the VierLicht project root):
         pip install openai numpy
         pip install -e ./AnchorBreak
    4. Verify:  curl http://localhost:11434/v1/models

HOW TO RUN
    Option A — run this file directly:
        python agent_council.py --check              # verify Ollama
        python agent_council.py --task base-competition

    Option B — via the MLAgentBench harness:
        python main.py --task base-competition --agent-type CouncilAgent

    Environment variables:
        OLLAMA_BASE_URL   (default: http://localhost:11434/v1)
        OLLAMA_API_KEY    (default: "ollama")
"""

import os
import re
import sys
import json
import math
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

# ── Path setup ────────────────────────────────────────────────────────────── #
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "AnchorBreak" / "src"))
sys.path.insert(0, str(_ROOT))

import numpy as np
from openai import OpenAI

from MLAgentBench.agents.agent import Agent
from MLAgentBench.schema import Action
from task_assignment import optimize_assignment

# AnchorBreak — required.
from anchorbreak.anchor_detector import compute_anchor_metrics
from anchorbreak.config import AgentConfig
from anchorbreak.schemas import ExperimentResult


# ────────────────────────────────────────────────────────────────────────────── #
# Logging                                                                       #
# ────────────────────────────────────────────────────────────────────────────── #
_LOG_FILE = None


def _ts():
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _log(msg, *, prefix="council"):
    line = f"[{prefix} {_ts()}] {msg}"
    print(line, flush=True)
    if _LOG_FILE:
        os.makedirs(os.path.dirname(_LOG_FILE), exist_ok=True)
        with open(_LOG_FILE, "a") as f:
            f.write(line + "\n")


@contextmanager
def _timed(label):
    _log(f"{label} — started")
    t0 = time.monotonic()
    try:
        yield
    finally:
        _log(f"{label} — finished ({time.monotonic() - t0:.1f}s)")


# ────────────────────────────────────────────────────────────────────────────── #
# Thought Anchor System                                                         #
# ────────────────────────────────────────────────────────────────────────────── #
@dataclass
class ThoughtEntry:
    """One entry in the reasoning ledger."""
    iteration: int
    hypothesis: str          # what was tried
    family: str              # approach family label
    rationale: str           # why this was tried
    outcome: str             # what happened (score, crash, etc.)
    conclusion: str          # keep / reject / pivot
    score: Optional[float] = None
    prev_best: Optional[float] = None
    is_counter: bool = False


@dataclass
class ThoughtAnchor:
    """Structured reasoning ledger that accumulates across the refinement loop.

    Injected into every LLM prompt so models never lose context about what
    has been tried, what worked, what failed, and why.
    """
    entries: List[ThoughtEntry] = field(default_factory=list)
    best_score: float = 0.0
    best_family: str = "none"
    stagnation_count: int = 0

    def record(self, iteration: int, hypothesis: str, family: str,
               rationale: str, score: Optional[float], prev_best: float,
               is_counter: bool = False):
        """Record an experiment result and auto-generate the conclusion."""
        if score is None:
            outcome = "method crashed at runtime"
            conclusion = "reject — fix the crash before trying new ideas"
        elif score > prev_best + 1e-6:
            outcome = f"score improved: {prev_best:.4f} -> {score:.4f} (+{score - prev_best:.4f})"
            conclusion = "retain — this direction is working"
            self.best_score = score
            self.best_family = family
            self.stagnation_count = 0
        else:
            outcome = f"no improvement: {prev_best:.4f} -> {score:.4f}"
            conclusion = "reject — this change did not help"
            self.stagnation_count += 1

        entry = ThoughtEntry(
            iteration=iteration,
            hypothesis=hypothesis,
            family=family,
            rationale=rationale,
            outcome=outcome,
            conclusion=conclusion,
            score=score,
            prev_best=prev_best,
            is_counter=is_counter,
        )
        self.entries.append(entry)
        _log(f"[ThoughtAnchor] #{iteration} family={family} "
             f"score={score} conclusion={conclusion}")
        return entry

    def format_for_prompt(self, max_entries: int = 10) -> str:
        """Render the ledger as a compact text block for LLM prompts."""
        if not self.entries:
            return ""

        recent = self.entries[-max_entries:]
        lines = [
            "=== THOUGHT ANCHOR — EXPERIMENT HISTORY ===",
            f"Best score so far: {self.best_score:.4f} (family: {self.best_family})",
            f"Consecutive non-improvements: {self.stagnation_count}",
            "",
        ]
        for e in recent:
            tag = " [COUNTER-HYPOTHESIS]" if e.is_counter else ""
            lines.append(
                f"  #{e.iteration}{tag} | family: {e.family}\n"
                f"    hypothesis: {e.hypothesis}\n"
                f"    rationale:  {e.rationale}\n"
                f"    outcome:    {e.outcome}\n"
                f"    conclusion: {e.conclusion}"
            )
        lines.append("")

        rejected = [e.family for e in self.entries if "reject" in e.conclusion]
        if rejected:
            lines.append(f"Rejected families: {', '.join(sorted(set(rejected)))}")
        lines.append(
            "DO NOT re-propose approaches from rejected families unless you "
            "have a specific reason why the previous attempt failed that you "
            "can now fix."
        )
        lines.append("=== END THOUGHT ANCHOR ===")
        return "\n".join(lines)

    def rejected_families(self) -> set:
        return {e.family for e in self.entries if "reject" in e.conclusion}

    def save(self, path: str):
        """Persist the ledger to a JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump([asdict(e) for e in self.entries], f, indent=2,
                      default=str)
        _log(f"[ThoughtAnchor] saved {len(self.entries)} entries -> {path}")


# ────────────────────────────────────────────────────────────────────────────── #
# Ollama connection                                                             #
# ────────────────────────────────────────────────────────────────────────────── #
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_KEY  = os.getenv("OLLAMA_API_KEY",  "ollama")


def make_client() -> OpenAI:
    return OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)


def check_ollama_health():
    import urllib.request, urllib.error
    base = OLLAMA_BASE_URL.replace("/v1", "").rstrip("/")
    tags_url = f"{base}/api/tags"
    _log(f"health check: GET {tags_url}")
    try:
        with urllib.request.urlopen(
                urllib.request.Request(tags_url), timeout=10) as resp:
            data = json.loads(resp.read().decode())
        names = [m.get("name", "?") for m in data.get("models", [])]
        _log(f"Ollama is UP — {len(names)} model(s): {names}")
        return True
    except Exception as e:
        _log(f"Ollama is DOWN: {e}")
        return False


# ────────────────────────────────────────────────────────────────────────────── #
# Capability matrix                                                             #
# ────────────────────────────────────────────────────────────────────────────── #
SKILLS = ["coding", "math", "ml_science", "data", "debugging"]

CAPABILITY = {
    #                           coding  math  ml_sci  data  debug
    "gemma4:26b":           [0.80, 0.88, 0.90, 0.82, 0.78],
    "qwen3:32b":            [0.93, 0.88, 0.80, 0.82, 0.85],
    "ministral-3:14b":      [0.78, 0.72, 0.75, 0.78, 0.88],
    "llama3.2-vision:11b":  [0.72, 0.70, 0.75, 0.88, 0.75],
}

LEAD_REQ     = np.array([0.0, 0.6, 0.9, 0.3, 0.0])
ENGINEER_REQ = np.array([0.95, 0.0, 0.0, 0.0, 0.3])
REFINE_REQ   = np.array([0.3, 0.0, 0.0, 0.0, 0.95])


def build_matrix():
    models = list(CAPABILITY)
    M = np.array([CAPABILITY[m] for m in models], dtype=float)
    col_max = M.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1.0
    _log(f"capability matrix: {len(models)} models x {len(SKILLS)} skills")
    return models, M / col_max


def route(models, M, req):
    scores = M @ req
    idx = int(np.argmax(scores))
    _log(f"route: best={models[idx]} (score={scores[idx]:.3f})")
    return models[idx]


# ────────────────────────────────────────────────────────────────────────────── #
# Default jobs                                                                  #
# ────────────────────────────────────────────────────────────────────────────── #
DEFAULT_JOBS = [
    {"name": "method_design", "req": [0.0, 0.6, 0.9, 0.2, 0.0], "weight": 1.5},
    {"name": "data_pipeline", "req": [0.3, 0.0, 0.2, 0.9, 0.1], "weight": 1.0},
    {"name": "model_impl",    "req": [0.9, 0.1, 0.3, 0.1, 0.3], "weight": 1.2},
    {"name": "training_loop", "req": [0.8, 0.2, 0.2, 0.2, 0.6], "weight": 1.0},
    {"name": "eval_metrics",  "req": [0.3, 0.4, 0.6, 0.7, 0.1], "weight": 1.0},
    {"name": "debug_and_fix", "req": [0.5, 0.0, 0.0, 0.1, 0.95], "weight": 1.3},
]


def _parse_jobs_json(text):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        _log("_parse_jobs_json: no JSON array found")
        return None
    try:
        raw = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError) as e:
        _log(f"_parse_jobs_json: JSON decode failed: {e}")
        return None
    jobs = []
    for item in (raw if isinstance(raw, list) else []):
        if not isinstance(item, dict):
            continue
        skills = item.get("skills", {})
        req = [min(1.0, max(0.0, float(skills.get(s, 0.0)))) for s in SKILLS]
        if sum(req) == 0:
            continue
        weight = min(2.0, max(0.5, float(item.get("weight", 1.0))))
        jobs.append({"name": str(item.get("name", "job"))[:40],
                     "req": req, "weight": weight})
    _log(f"_parse_jobs_json: {len(jobs)} valid job(s)")
    return jobs or None


# ────────────────────────────────────────────────────────────────────────────── #
# Planner                                                                       #
# ────────────────────────────────────────────────────────────────────────────── #
def decompose_problem(planner_model):
    skill_schema = ", ".join(f'"{s}": float' for s in SKILLS)

    def _decompose(problem):
        client = make_client()
        prompt = (
            "Break the research problem below into 4-7 concrete subtasks. "
            f"Rate each skill in {SKILLS} on 0-1 and give a weight in [0.5, 2.0]. "
            "Return ONLY a JSON list; each item: "
            '{"name": str, "skills": {' + skill_schema + '}, "weight": float}.'
            "\n\nRESEARCH PROBLEM:\n" + problem
        )
        with _timed(f"planner ({planner_model})"):
            try:
                resp = client.chat.completions.create(
                    model=planner_model,
                    messages=[
                        {"role": "system",
                         "content": "You plan ML projects as structured, "
                                    "skill-tagged subtasks."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.5, max_tokens=512,
                )
                jobs = _parse_jobs_json(resp.choices[0].message.content)
            except Exception as e:
                _log(f"planner FAILED: {e}")
                jobs = None
        if jobs:
            _log(f"decomposition: {[j['name'] for j in jobs]}")
        else:
            _log("using DEFAULT_JOBS")
        return jobs or DEFAULT_JOBS
    return _decompose


def _role_models(res, job_names, R):
    out = {}
    for role, req in (("lead", LEAD_REQ), ("engineer", ENGINEER_REQ),
                      ("refiner", REFINE_REQ)):
        j = int(np.argmax(R @ req))
        out[role] = res["assignment"][job_names[j]]
    return out


# ────────────────────────────────────────────────────────────────────────────── #
# LLM chat wrapper                                                             #
# ────────────────────────────────────────────────────────────────────────────── #
def _chat(client, model, messages, *, temperature=0.3, max_tokens=4096):
    _log(f"  _chat -> {model}  msgs={len(messages)}  temp={temperature}")
    t0 = time.monotonic()
    try:
        resp = client.chat.completions.create(
            model=model, messages=messages,
            temperature=temperature, max_tokens=max_tokens,
        )
    except Exception as e:
        _log(f"  _chat FAILED ({time.monotonic() - t0:.1f}s): {e}")
        raise
    content = resp.choices[0].message.content
    elapsed = time.monotonic() - t0
    usage = resp.usage
    tok = (f"prompt={usage.prompt_tokens} compl={usage.completion_tokens}"
           if usage else "no usage info")
    _log(f"  _chat <- {len(content)} chars  {tok}  ({elapsed:.1f}s)")
    return content


# ────────────────────────────────────────────────────────────────────────────── #
# Design session                                                                #
# ────────────────────────────────────────────────────────────────────────────── #
def council_design_session(problem, lead_model, engineer_model,
                           thought_anchor=None, max_turns=6):
    """Lead + Engineer design MyMethod.py.  ThoughtAnchor context is injected."""
    client = make_client()
    _log(f"design session: lead={lead_model}  eng={engineer_model}")

    anchor_block = ""
    if thought_anchor and thought_anchor.entries:
        anchor_block = "\n\n" + thought_anchor.format_for_prompt() + "\n\n"

    task_prompt = (
        "Collaborate to design ONE concrete, implementable method that beats the "
        "baseline for the ML research problem below, and produce the COMPLETE "
        "contents of methods/MyMethod.py.\n\n"
        "STRICT REQUIREMENTS — the file will fail to import if any of these are wrong:\n"
        "1. Import MUST be: `from methods.BaseMethod import BaseMethod`\n"
        "2. Class MUST be named exactly `MyMethod`: `class MyMethod(BaseMethod):`\n"
        "3. MUST implement: `def run(self, net, retain_loader, forget_loader, val_loader)`\n"
        "4. Engineer gives the COMPLETE file in a single ```python block."
        f"{anchor_block}"
        "\n\nRESEARCH PROBLEM:\n" + problem
    )

    lead_messages = [
        {"role": "system",
         "content": "You are an ML Research Lead. Steer the design, propose ideas, "
                    "and guide the Engineer. End with TASK_DONE when the "
                    "implementation is complete."},
        {"role": "user", "content": task_prompt},
    ]
    engineer_messages = [
        {"role": "system",
         "content": "You are an ML Research Engineer. Write the full "
                    "methods/MyMethod.py in one ```python block."},
        {"role": "user", "content": task_prompt},
    ]

    transcript = []
    for turn in range(1, max_turns + 1):
        _log(f"design turn {turn}/{max_turns} — Lead")
        lead_text = _chat(client, lead_model, lead_messages,
                          temperature=0.4, max_tokens=4096)
        transcript.append(f"[Lead]\n{lead_text}")
        lead_messages.append({"role": "assistant", "content": lead_text})
        if "TASK_DONE" in lead_text:
            _log(f"Lead said TASK_DONE at turn {turn}")
            break

        _log(f"design turn {turn}/{max_turns} — Engineer")
        engineer_messages.append({"role": "user", "content": lead_text})
        eng_text = _chat(client, engineer_model, engineer_messages,
                         temperature=0.2, max_tokens=8192)
        transcript.append(f"[Engineer]\n{eng_text}")
        engineer_messages.append({"role": "assistant", "content": eng_text})
        lead_messages.append({"role": "user", "content": eng_text})

    _log(f"design session done — {len(transcript)} messages")
    return "\n\n".join(transcript)


def counter_design_session(problem, lead_model, engineer_model,
                           thought_anchor, max_turns=6):
    """Design session that escapes the current family using ThoughtAnchor."""
    client = make_client()
    anchor_text = thought_anchor.format_for_prompt()
    rejected = ", ".join(sorted(thought_anchor.rejected_families())) or "none"
    _log(f"counter-design: rejected_families=[{rejected}]")

    task_prompt = (
        "Collaborate to design ONE concrete, implementable method for the ML "
        "research problem below.\n\n"
        "CRITICAL CONTEXT — read the experiment history below carefully. "
        "The team is stuck. You MUST propose a fundamentally different approach "
        "from a DIFFERENT family than any previously tried.\n\n"
        f"{anchor_text}\n\n"
        "STRICT REQUIREMENTS — the file will fail to import if any of these are wrong:\n"
        "1. Import MUST be: `from methods.BaseMethod import BaseMethod`\n"
        "2. Class MUST be named exactly `MyMethod`: `class MyMethod(BaseMethod):`\n"
        "3. MUST implement: `def run(self, net, retain_loader, forget_loader, val_loader)`\n\n"
        "Produce the COMPLETE contents of methods/MyMethod.py in a single "
        "```python block.\n\nRESEARCH PROBLEM:\n" + problem
    )

    lead_messages = [
        {"role": "system",
         "content": "You are an ML Research Lead running a counter-hypothesis "
                    "session. Study the experiment history. Propose something "
                    "fundamentally different. End with TASK_DONE."},
        {"role": "user", "content": task_prompt},
    ]
    engineer_messages = [
        {"role": "system",
         "content": "You are an ML Research Engineer. The Lead will propose a "
                    "novel approach. Implement it fully in one ```python block."},
        {"role": "user", "content": task_prompt},
    ]

    transcript = []
    for turn in range(1, max_turns + 1):
        _log(f"counter turn {turn}/{max_turns} — Lead")
        lead_text = _chat(client, lead_model, lead_messages,
                          temperature=0.5, max_tokens=4096)
        transcript.append(f"[Lead-counter]\n{lead_text}")
        lead_messages.append({"role": "assistant", "content": lead_text})
        if "TASK_DONE" in lead_text:
            break

        _log(f"counter turn {turn}/{max_turns} — Engineer")
        engineer_messages.append({"role": "user", "content": lead_text})
        eng_text = _chat(client, engineer_model, engineer_messages,
                         temperature=0.2, max_tokens=8192)
        transcript.append(f"[Engineer-counter]\n{eng_text}")
        engineer_messages.append({"role": "assistant", "content": eng_text})
        lead_messages.append({"role": "user", "content": eng_text})

    code = _extract_code("\n\n".join(transcript))
    family = _classify_family(client, lead_model, code)
    _log(f"counter-design done: family='{family}'  code={len(code)} chars")
    return family, code


# ────────────────────────────────────────────────────────────────────────────── #
# Refiner (with ThoughtAnchor context)                                         #
# ────────────────────────────────────────────────────────────────────────────── #
def refine_once(refiner_model, problem, current_code, dev_score,
                thought_anchor, error_text=None):
    """Single-turn improvement informed by the full reasoning history.

    Returns (hypothesis_description, family_label, new_code).
    """
    client = make_client()
    mode = "crash-fix" if error_text else "improvement"
    _log(f"refine_once: model={refiner_model}  mode={mode}  score={dev_score:.4f}")

    anchor_text = thought_anchor.format_for_prompt()

    if error_text:
        context = (
            f"The method CRASHED:\n```\n{error_text}\n```\n"
            "Fix the crash AND keep the method runnable."
        )
    else:
        context = (
            f"This method scored {dev_score:.4f} on the dev set. "
            "Make ONE targeted improvement while keeping it runnable."
        )

    prompt = (
        f"Research problem:\n{problem}\n\n"
        f"{anchor_text}\n\n"
        f"Current methods/MyMethod.py:\n```python\n{current_code}\n```\n\n"
        f"{context}\n\n"
        "STRICT REQUIREMENTS — do not change these or the file will fail to import:\n"
        "1. Import MUST be: `from methods.BaseMethod import BaseMethod`\n"
        "2. Class MUST be named exactly `MyMethod`: `class MyMethod(BaseMethod):`\n"
        "3. MUST implement: `def run(self, net, retain_loader, forget_loader, val_loader)`\n\n"
        "REQUIRED FORMAT — start your response with these two lines:\n"
        "HYPOTHESIS: <one-sentence description of what you are changing and why>\n"
        "FAMILY: <single-word category: optimization, architecture, "
        "feature_engineering, robustness, hyperparameter, bugfix, etc.>\n"
        "Then provide the COMPLETE updated file as one ```python block."
    )

    reply = _chat(client, refiner_model,
                  [{"role": "system",
                    "content": "You are a meticulous ML research engineer. "
                               "Study the experiment history before making changes."},
                   {"role": "user", "content": prompt}],
                  temperature=0.2, max_tokens=8192)

    hyp_match = re.search(r"HYPOTHESIS:\s*([^\n]+)", reply, re.IGNORECASE)
    hypothesis = hyp_match.group(1).strip() if hyp_match else "unspecified change"

    fam_match = re.search(r"FAMILY:\s*([^\n]+)", reply, re.IGNORECASE)
    family = fam_match.group(1).strip().lower() if fam_match else "optimization"

    code = _extract_code(reply)
    _log(f"refine_once: hypothesis='{hypothesis}'  family='{family}'  "
         f"code={len(code)} chars")
    return hypothesis, family, code


def _classify_family(client, model, code):
    prompt = (
        "Single-word family for this approach "
        "(optimization, architecture, features, ensemble, regularization)?\n"
        f"```python\n{code[:3000]}\n```\nRespond with ONLY the word."
    )
    try:
        reply = _chat(client, model,
                      [{"role": "system", "content": "Classify code."},
                       {"role": "user", "content": prompt}],
                      temperature=0.0, max_tokens=32)
        return reply.strip().lower().split()[0]
    except Exception:
        return "unknown"


def _extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if blocks:
        _log(f"_extract_code: {len(blocks)} block(s), using last")
        return blocks[-1].strip()
    _log("_extract_code: no code block found — using raw text")
    return text.strip()


# ────────────────────────────────────────────────────────────────────────────── #
# CouncilAgent                                                                  #
# ────────────────────────────────────────────────────────────────────────────── #
class CouncilAgent(Agent):
    """Capability-routed council with ThoughtAnchor reasoning ledger."""

    def __init__(self, args, env):
        super().__init__(args, env)

        global _LOG_FILE
        self._log_path = os.path.join(self.log_dir, "council.log")
        _LOG_FILE = self._log_path

        _log("=" * 60)
        _log("CouncilAgent initialising")

        self.models, self.M = build_matrix()
        self.max_refine = max(1, getattr(args, "agent_max_steps", 10) // 5)
        self.tau = float(getattr(args, "assign_tau", 0.0))
        self.load_cap = int(getattr(args, "assign_load_cap", 0))
        self._evals_path = os.path.join(
            getattr(args, "work_dir", "."), args.task, "output",
            "idea_evals.json",
        )
        self._anchor_cfg = AgentConfig()
        self._thought_anchor_path = os.path.join(
            self.log_dir, "thought_anchor.json"
        )

        _log(f"config: max_refine={self.max_refine}  tau={self.tau}  "
             f"load_cap={self.load_cap}")
        _log("init complete")

    # ── helpers ───────────────────────────────────────────────────────────── #

    def _install_code(self, env, code):
        target = os.path.join(env.work_dir, "methods", "MyMethod.py")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as f:
            f.write(code.rstrip() + "\n")
        _log(f"installed code -> {target}  ({len(code)} chars)")

    def _run_dev(self, env):
        _log("running dev evaluation ...")
        with _timed("dev evaluation"):
            result = env.execute(Action("Execute Script", {
                "script_name_and_args": "python main.py -m my_method -p dev",
            }))
        if result is None:
            _log("dev returned None")
        else:
            _log(f"dev returned {len(str(result))} chars")
        return result

    def _dev_score(self):
        if not os.path.exists(self._evals_path):
            _log(f"_dev_score: NOT FOUND {self._evals_path}")
            return None
        try:
            with open(self._evals_path) as f:
                impls = json.load(f).get("implementations", [])
            devs = [i["performance"] for i in impls
                    if i.get("phase") == "dev" and i.get("performance") is not None]
            if devs:
                best = max(devs)
                _log(f"_dev_score: {len(devs)} result(s), best={best:.4f}")
                return best
            _log(f"_dev_score: 0 dev scores in {len(impls)} impl(s)")
            return None
        except Exception as e:
            _log(f"_dev_score: error: {e}")
            return None

    def _parse_error(self, result):
        if result is None:
            return None
        text = str(result)
        if ("Traceback (most recent call last)" in text
                or "subprocess.CalledProcessError" in text):
            _log("detected crash in output")
            return text[-2000:]
        return None

    @staticmethod
    def _make_experiment_result(exp_id, family, metric_value, best_metric):
        return ExperimentResult(
            experiment_id=exp_id,
            condition="anchorbreak",
            hypothesis_id=f"hyp_{exp_id}",
            family=family,
            status="completed",
            metric_name="dev_score",
            metric_value=metric_value,
            baseline_metric=best_metric,
            decision=("retain" if metric_value is not None
                       and metric_value > best_metric else "reject"),
            created_at=datetime.now(timezone.utc),
        )

    # ── main loop ─────────────────────────────────────────────────────────── #

    def run(self, env):
        wall_start = time.monotonic()
        problem = env.research_problem
        anchor = ThoughtAnchor()

        _log("=" * 60)
        _log("CouncilAgent.run() STARTING")
        _log(f"ollama: {OLLAMA_BASE_URL}  roster: {self.models}")

        if not check_ollama_health():
            _log("WARNING: Ollama unreachable")

        # ── 0) Decompose ─────────────────────────────────────────────────── #
        _log("-" * 40)
        _log("PHASE 0: Decomposition")
        planner = route(self.models, self.M, LEAD_REQ)
        with _timed("decomposition"):
            jobs = decompose_problem(planner)(problem)
        job_names = [j["name"] for j in jobs]
        R = np.array([j["req"] for j in jobs], dtype=float)
        w = np.array([j["weight"] for j in jobs], dtype=float)

        # ── 1) Task assignment ───────────────────────────────────────────── #
        _log("-" * 40)
        _log("PHASE 1: Task assignment")
        cap = self.load_cap or max(1, math.ceil(len(jobs) / len(self.models)))
        with _timed("optimize_assignment"):
            res = optimize_assignment(self.M, self.models, R, job_names,
                                      [cap] * len(self.models), w=w, tau=self.tau)
        _log(f"bottleneck={res['bottleneck']:.3f}  "
             f"total_fit={res['total_fit']:.3f}")
        for jn in job_names:
            _log(f"  {jn:<18} -> {res['assignment'][jn]}  "
                 f"(fit {res['fit'][jn]:.3f})")

        # ── 2) Role assignment ───────────────────────────────────────────── #
        _log("-" * 40)
        _log("PHASE 2: Roles")
        roles = _role_models(res, job_names, R)
        lead, engineer, refiner = roles["lead"], roles["engineer"], roles["refiner"]
        _log(f"  Lead={lead}  Engineer={engineer}  Refiner={refiner}")

        # ── 3) Initial design ────────────────────────────────────────────── #
        _log("-" * 40)
        _log("PHASE 3: Design session")
        with _timed("design session"):
            transcript = council_design_session(problem, lead, engineer, anchor)
        code = _extract_code(transcript)
        self._install_code(env, code)

        # ── 4) First evaluation ──────────────────────────────────────────── #
        _log("-" * 40)
        _log("PHASE 4: Initial evaluation")
        result = self._run_dev(env)
        best = self._dev_score() or 0.0
        _log(f"initial score = {best:.4f}")

        # Record the initial design in the thought anchor
        anchor.record(
            iteration=0,
            hypothesis="initial design from Lead + Engineer session",
            family="baseline_design",
            rationale="first attempt at the problem",
            score=best,
            prev_best=0.0,
        )

        # AnchorBreak bookkeeping
        experiments = [
            self._make_experiment_result("exp_000", "baseline_design", best, 0.0)
        ]
        counter_hypotheses_used = 0

        # ── 5) Refine loop ───────────────────────────────────────────────── #
        _log("-" * 40)
        _log(f"PHASE 5: Refinement (max {self.max_refine} iterations)")

        for it in range(1, self.max_refine + 1):
            _log(f"--- iteration {it}/{self.max_refine} ---")
            error = self._parse_error(result)
            if error:
                _log("previous run crashed")

            # Refine with full ThoughtAnchor context
            with _timed(f"refine {it}"):
                hypothesis, family, new_code = refine_once(
                    refiner, problem, code, best, anchor, error_text=error)

            self._install_code(env, new_code)
            result = self._run_dev(env)
            new = self._dev_score() or best

            _log(f"refine {it} [{family}]: {best:.4f} -> {new:.4f}  "
                 f"delta={new - best:+.4f}")

            # Record in ThoughtAnchor
            rationale = ("fix runtime crash" if error
                         else f"improve on {best:.4f}")
            anchor.record(
                iteration=it,
                hypothesis=hypothesis,
                family=family,
                rationale=rationale,
                score=new if not error else (new if new > best else None),
                prev_best=best,
            )

            # AnchorBreak bookkeeping
            experiments.append(
                self._make_experiment_result(f"exp_{it:03d}", family, new, best))

            if new > best:
                _log(f"NEW BEST: {best:.4f} -> {new:.4f}")
                best, code = new, new_code

            # ── AnchorBreak convergence check ────────────────────────── #
            _log("AnchorBreak check ...")
            metrics = compute_anchor_metrics(
                experiments, self._anchor_cfg,
                metric_direction="maximize",
                counter_hypotheses_used=counter_hypotheses_used,
            )
            _log(f"  convergence={metrics.premature_convergence_score:.3f}  "
                 f"counter_req={metrics.counter_hypothesis_required}")
            for r in metrics.trigger_reasons:
                _log(f"  trigger: {r}")

            if metrics.counter_hypothesis_required:
                _log(">>> CONVERGENCE — launching counter-design <<<")
                self._install_code(env, code)

                with _timed("counter-design"):
                    cfamily, ccode = counter_design_session(
                        problem, lead, engineer, anchor)
                self._install_code(env, ccode)
                result = self._run_dev(env)
                cnew = self._dev_score() or best

                _log(f"counter [{cfamily}]: {best:.4f} -> {cnew:.4f}")

                anchor.record(
                    iteration=it,
                    hypothesis=f"counter-hypothesis: escape to {cfamily}",
                    family=cfamily,
                    rationale="AnchorBreak detected premature convergence; "
                              "trying a fundamentally different approach",
                    score=cnew,
                    prev_best=best,
                    is_counter=True,
                )
                experiments.append(
                    self._make_experiment_result(
                        f"exp_{it:03d}_ctr", cfamily, cnew, best))
                counter_hypotheses_used += 1

                if cnew > best:
                    _log(f"counter is NEW BEST: {best:.4f} -> {cnew:.4f}")
                    best, code = cnew, ccode
                else:
                    _log("counter did not improve; reverting")
                    self._install_code(env, code)
                continue

            # Early stop
            if new <= best + 1e-6 and not error:
                _log("no improvement — stopping early")
                break

        # ── 6) Submit ────────────────────────────────────────────────────── #
        anchor.save(self._thought_anchor_path)

        wall = time.monotonic() - wall_start
        _log("-" * 40)
        _log("PHASE 6: Submit")
        _log(f"best={best:.4f}  experiments={len(experiments)}  "
             f"counters={counter_hypotheses_used}  "
             f"thought_entries={len(anchor.entries)}  "
             f"wall={wall:.0f}s ({wall / 60:.1f}min)")

        env.execute(Action("Final Answer", {
            "final_solution": "Council (Ollama); method in methods/MyMethod.py",
            "best_score": best,
        }))
        _log("CouncilAgent.run() FINISHED")
        _log("=" * 60)
        return f"CouncilAgent finished; best dev score = {best:.4f}"


# ────────────────────────────────────────────────────────────────────────────── #
# __main__                                                                      #
# ────────────────────────────────────────────────────────────────────────────── #
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="CouncilAgent — Ollama-backed multi-model council.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python agent_council.py --check
  python agent_council.py --task base-competition
  python agent_council.py --task base-competition --agent-max-steps 20
""",
    )
    parser.add_argument("--check", action="store_true",
                        help="Check Ollama connectivity and exit.")
    parser.add_argument("--task", default="base-competition")
    parser.add_argument("--work-dir", default="./runs")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--agent-max-steps", type=int, default=10)
    parser.add_argument("--assign-tau", type=float, default=0.0)
    parser.add_argument("--assign-load-cap", type=int, default=0)
    args = parser.parse_args()

    if args.check:
        print(f"Endpoint: {OLLAMA_BASE_URL}")
        print(f"Matrix:   {list(CAPABILITY.keys())}\n")
        ok = check_ollama_health()
        if ok:
            import urllib.request
            base = OLLAMA_BASE_URL.replace("/v1", "").rstrip("/")
            try:
                with urllib.request.urlopen(f"{base}/api/tags", timeout=10) as r:
                    pulled = {m["name"] for m in
                              json.loads(r.read()).get("models", [])}
            except Exception:
                pulled = set()
            missing = [m for m in CAPABILITY if m not in pulled]
            if missing:
                print(f"\nMISSING: {missing}")
                print("Run:  " + " && ".join(f"ollama pull {m}" for m in missing))
                sys.exit(1)
            print("\nAll models present. Ready.")
            sys.exit(0)
        print("\nFix Ollama first.")
        sys.exit(1)

    from MLAgentBench.environment import Environment
    from MLAgentBench.prepare_task import prepare_task

    run_args = argparse.Namespace(
        task=args.task,
        work_dir=args.work_dir,
        log_dir=args.log_dir or os.path.join(args.work_dir, args.task, "logs"),
        agent_max_steps=args.agent_max_steps,
        assign_tau=args.assign_tau,
        assign_load_cap=args.assign_load_cap,
        agent_type="CouncilAgent",
        llm_name="ollama",
        edit_script_llm_name="ollama",
        fast_llm_name="ollama",
        device=0, python="python", resume=None, resume_step=0,
        max_steps_in_context=3, max_observation_steps_in_context=3,
        max_retries=5, interactive=False,
    )

    print(f"Preparing '{args.task}' ...")
    prepare_task(run_args)
    env = Environment(run_args)
    os.makedirs(run_args.log_dir, exist_ok=True)

    print("Instantiating CouncilAgent ...")
    agent = CouncilAgent(run_args, env)

    print(f"Running ...\n{'=' * 60}")
    try:
        result = agent.run(env)
        print(f"\n{'=' * 60}\n{result}")
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)