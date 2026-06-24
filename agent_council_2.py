"""CouncilAgent — capability-routed multi-LLM council for MLRC-Bench.

All agents are served by a local Ollama instance (OpenAI-compatible API at
localhost:11434/v1). No cloud auth required — the openai client talks directly
to Ollama with a dummy key.

GPU layout (4x A100):
  GPU 0-2  Ollama model server  (CUDA_VISIBLE_DEVICES=0,1,2 ollama serve)
  GPU 3    python main.py       (CUDA_VISIBLE_DEVICES=3 set by start_council.sh)

SETUP
    ollama pull <model-a>   # reasoning lead
    ollama pull <model-b>   # engineer/coder
    ollama pull <model-c>   # refiner/debugger
    bash scripts/start_council.sh

CAPABILITY MATRIX
    Keys are Ollama model names (e.g. "gemma4:26b").
    Values are skill scores across [coding, math, ml_science, data, debugging].

FLOW
    1. Planner decomposes research problem into skill-tagged subtasks (JSON).
    2. Maximin GAP solver routes each subtask to the best-fit model.
    3. Lead + Engineer run a turn-by-turn conversation to design MyMethod.py.
    4. Harness runs the experiment on GPU 3.
    5. Refiner patches code if score stalls or training crashes.
"""

import os
import re
import sys
import json
import math

import numpy as np
from openai import OpenAI

from MLAgentBench.agents.agent import Agent
from MLAgentBench.schema import Action

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task_assignment import optimize_assignment


# --------------------------------------------------------------------------- #
# Ollama connection                                                            #
# --------------------------------------------------------------------------- #
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_KEY  = os.getenv("OLLAMA_API_KEY",  "ollama")   # Ollama ignores this


def make_client():
    """Return an openai.OpenAI client pointed at the local Ollama server."""
    return OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)


# --------------------------------------------------------------------------- #
# Capability matrix                                                            #
# --------------------------------------------------------------------------- #
# Keys are exact Ollama model names — update once models are confirmed.
# Values: [coding, math, ml_science, data, debugging]  (0-1 scale)
SKILLS = ["coding", "math", "ml_science", "data", "debugging"]
CAPABILITY = {
    #                               coding  math  ml_sci  data  debug
    "gemma4:26b":               [0.80,  0.88,  0.90,  0.82,  0.78],  # reasoning lead
    "qwen3:32b":                [0.93,  0.88,  0.80,  0.82,  0.85],  # engineer/coder
    "ministral-3:14b":          [0.78,  0.72,  0.75,  0.78,  0.88],  # refiner/debugger
    "llama3.2-vision:11b":      [0.72,  0.70,  0.75,  0.88,  0.75],  # data/visual
}

LEAD_REQ     = np.array([0.0, 0.6, 0.9, 0.3, 0.0])
ENGINEER_REQ = np.array([0.95, 0.0, 0.0, 0.0, 0.3])
REFINE_REQ   = np.array([0.3, 0.0, 0.0, 0.0, 0.95])


def build_matrix():
    models = list(CAPABILITY)
    M = np.array([CAPABILITY[m] for m in models], dtype=float)
    col_max = M.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1.0
    return models, M / col_max


def route(models, M, req):
    return models[int(np.argmax(M @ req))]


# --------------------------------------------------------------------------- #
# Default jobs (fallback if planner JSON parse fails)                         #
# --------------------------------------------------------------------------- #
DEFAULT_JOBS = [
    {"name": "method_design", "req": [0.0, 0.6, 0.9, 0.2, 0.0], "weight": 1.5},
    {"name": "data_pipeline", "req": [0.3, 0.0, 0.2, 0.9, 0.1], "weight": 1.0},
    {"name": "model_impl",    "req": [0.9, 0.1, 0.3, 0.1, 0.3], "weight": 1.2},
    {"name": "training_loop", "req": [0.8, 0.2, 0.2, 0.2, 0.6], "weight": 1.0},
    {"name": "eval_metrics",  "req": [0.3, 0.4, 0.6, 0.7, 0.1], "weight": 1.0},
    {"name": "debug_and_fix", "req": [0.5, 0.0, 0.0, 0.1, 0.95], "weight": 1.3},
]


def _parse_jobs_json(text):
    """Extract first JSON array from text and coerce to list of job dicts."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        raw = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return None
    jobs = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        skills = item.get("skills", {})
        req = [min(1.0, max(0.0, float(skills.get(s, 0.0)))) for s in SKILLS]
        if sum(req) == 0:
            continue
        weight = min(2.0, max(0.5, float(item.get("weight", 1.0))))
        jobs.append({"name": str(item.get("name", "job"))[:40],
                     "req": req, "weight": weight})
    return jobs or None


# --------------------------------------------------------------------------- #
# Step 1 — Planner decomposes the problem into subtasks                       #
# --------------------------------------------------------------------------- #
def decompose_problem(planner_model):
    """Ask planner_model to break the problem into structured subtasks."""
    def _decompose(problem):
        client = make_client()
        prompt = (
            "Break the research problem below into 4-7 concrete subtasks needed to "
            "design AND implement a method that beats the baseline. For EACH subtask, "
            f"rate how strongly it needs each skill in {SKILLS} on a 0-1 scale, and "
            "give an importance weight in [0.5, 2.0]. Return ONLY a JSON list; each "
            'item: {"name": str, "skills": {"coding": float, "math": float, '
            '"ml_science": float, "data": float, "debugging": float}, "weight": float}.'
            "\n\nRESEARCH PROBLEM:\n" + problem
        )
        try:
            resp = client.chat.completions.create(
                model=planner_model,
                messages=[
                    {"role": "system", "content": "You are an ML research lead who "
                     "plans a project as a small set of structured, skill-tagged subtasks."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
                max_tokens=2048,
            )
            jobs = _parse_jobs_json(resp.choices[0].message.content)
        except Exception:
            jobs = None
        return jobs or DEFAULT_JOBS
    return _decompose


def _role_models(res, job_names, R):
    """Derive Lead / Engineer / Refiner from the optimized assignment."""
    out = {}
    for role, req in (("lead", LEAD_REQ), ("engineer", ENGINEER_REQ),
                      ("refiner", REFINE_REQ)):
        j = int(np.argmax(R @ req))
        out[role] = res["assignment"][job_names[j]]
    return out


# --------------------------------------------------------------------------- #
# Step 2 — CAMEL-free two-agent design session                                #
# --------------------------------------------------------------------------- #
def council_design_session(problem, lead_model, engineer_model, max_turns=6):
    """Turn-by-turn conversation between Lead and Engineer.

    The Lead steers the design; the Engineer writes the full methods/MyMethod.py.
    Returns the transcript (joined) so code can be extracted from it.
    """
    client = make_client()

    task_prompt = (
        "Collaborate to design ONE concrete, implementable method that beats the "
        "baseline for the ML research problem below, and produce the COMPLETE "
        "contents of methods/MyMethod.py for it.\n\n"
        "STRICT REQUIREMENTS — the file will fail to import if any of these are wrong:\n"
        "1. Import MUST be: `from methods.BaseMethod import BaseMethod`\n"
        "2. Class MUST be named exactly `MyMethod`: `class MyMethod(BaseMethod):`\n"
        "3. MUST implement: `def run(self, net, retain_loader, forget_loader, val_loader)`\n"
        "4. Engineer gives the COMPLETE file in a single ```python block.\n\n"
        "RESEARCH PROBLEM:\n" + problem
    )

    lead_messages = [
        {"role": "system", "content":
            "You are an ML Research Lead. Steer the design conversation, propose "
            "ideas, and guide the Engineer toward a complete implementation. "
            "When the implementation is finished, end your message with TASK_DONE."},
        {"role": "user", "content": task_prompt},
    ]
    engineer_messages = [
        {"role": "system", "content":
            "You are an ML Research Engineer. Listen to the Lead, write the full "
            "methods/MyMethod.py in a single ```python block, and iterate on "
            "feedback. When done, confirm the file is complete."},
        {"role": "user", "content": task_prompt},
    ]

    transcript = []
    for _ in range(max_turns):
        # Lead speaks
        lead_resp = client.chat.completions.create(
            model=lead_model,
            messages=lead_messages,
            temperature=0.4,
            max_tokens=4096,
        )
        lead_text = lead_resp.choices[0].message.content
        transcript.append(f"[Lead]\n{lead_text}")
        lead_messages.append({"role": "assistant", "content": lead_text})

        if "TASK_DONE" in lead_text:
            break

        # Engineer responds
        engineer_messages.append({"role": "user", "content": lead_text})
        eng_resp = client.chat.completions.create(
            model=engineer_model,
            messages=engineer_messages,
            temperature=0.2,
            max_tokens=8192,
        )
        eng_text = eng_resp.choices[0].message.content
        transcript.append(f"[Engineer]\n{eng_text}")
        engineer_messages.append({"role": "assistant", "content": eng_text})

        # Feed engineer's reply back to lead
        lead_messages.append({"role": "user", "content": eng_text})

    return "\n\n".join(transcript)


# --------------------------------------------------------------------------- #
# Step 3 — Refiner improves the code given a dev score or error               #
# --------------------------------------------------------------------------- #
def refine_once(refiner_model, problem, current_code, dev_score, error_text=None):
    """Single-turn improvement pass. Optionally receives a crash traceback."""
    client = make_client()

    if error_text:
        context = (
            f"The method CRASHED with this error:\n```\n{error_text}\n```\n"
            "Fix the crash AND keep the method runnable."
        )
    else:
        context = (
            f"This method scored {dev_score:.4f} on the dev set. "
            "Make ONE targeted improvement (fix a bug or strengthen the method) "
            "while keeping it runnable."
        )

    prompt = (
        f"Research problem:\n{problem}\n\n"
        f"Current methods/MyMethod.py:\n```python\n{current_code}\n```\n\n"
        f"{context}\n\n"
        "STRICT REQUIREMENTS — do not change these or the file will fail to import:\n"
        "1. Import MUST be: `from methods.BaseMethod import BaseMethod`\n"
        "2. Class MUST be named exactly `MyMethod`: `class MyMethod(BaseMethod):`\n"
        "3. MUST implement: `def run(self, net, retain_loader, forget_loader, val_loader)`\n\n"
        "Return the COMPLETE updated file as one ```python block."
    )

    resp = client.chat.completions.create(
        model=refiner_model,
        messages=[
            {"role": "system", "content": "You are a meticulous ML research engineer."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=8192,
    )
    return _extract_code(resp.choices[0].message.content)


def _extract_code(text):
    """Pull the last ```python ...``` block; fall back to the whole text."""
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else text.strip()


# --------------------------------------------------------------------------- #
# CouncilAgent                                                                 #
# --------------------------------------------------------------------------- #
class CouncilAgent(Agent):
    """Capability-routed council of Ollama-backed agents. Overrides run()."""

    def __init__(self, args, env):
        super().__init__(args, env)
        self.models, self.M = build_matrix()
        self._log = os.path.join(self.log_dir, "council.log")
        self.max_refine = max(1, getattr(args, "agent_max_steps", 10) // 5)
        self.tau = float(getattr(args, "assign_tau", 0.0))
        self.load_cap = int(getattr(args, "assign_load_cap", 0))
        self._evals_path = os.path.join(
            getattr(args, "work_dir", "."), args.task, "output", "idea_evals.json"
        )

    def _say(self, msg):
        print(f"[council] {msg}")
        os.makedirs(os.path.dirname(self._log), exist_ok=True)
        with open(self._log, "a") as f:
            f.write(msg + "\n")

    def _install_code(self, env, code):
        target = os.path.join(env.work_dir, "methods", "MyMethod.py")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as f:
            f.write(code.rstrip() + "\n")
        self._say(f"installed code -> {target}")
        return target

    def _run_dev(self, env):
        return env.execute(Action("Execute Script", {
            "script_name_and_args": "python main.py -m my_method -p dev",
        }))

    def _dev_score(self):
        try:
            with open(self._evals_path) as f:
                impls = json.load(f).get("implementations", [])
            devs = [i["performance"] for i in impls
                    if i.get("phase") == "dev" and i.get("performance") is not None]
            return max(devs) if devs else None
        except (OSError, json.JSONDecodeError, KeyError):
            return None

    def _parse_error(self, result):
        """Return the tail of output if training crashed, else None."""
        if result is None:
            return None
        text = str(result)
        if "Traceback (most recent call last)" in text or "subprocess.CalledProcessError" in text:
            return text[-2000:]
        return None

    # -- main loop ---------------------------------------------------------
    def run(self, env):
        problem = env.research_problem

        self._say(f"ollama={OLLAMA_BASE_URL}  roster={self.models}")

        # 0) Planner decomposes the problem.
        planner = route(self.models, self.M, LEAD_REQ)
        self._say(f"planner -> {planner}  decomposing ...")
        jobs = decompose_problem(planner)(problem)
        job_names = [j["name"] for j in jobs]
        R = np.array([j["req"] for j in jobs], dtype=float)
        w = np.array([j["weight"] for j in jobs], dtype=float)

        # 1) Assign every subtask to a model via maximin GAP.
        cap = self.load_cap or max(1, math.ceil(len(jobs) / len(self.models)))
        loads = [cap] * len(self.models)
        res = optimize_assignment(self.M, self.models, R, job_names, loads,
                                  w=w, tau=self.tau)
        self._say(f"assignment: bottleneck={res['bottleneck']:.3f} "
                  f"total_fit={res['total_fit']:.3f}  load={res['load']}")
        for jn in job_names:
            self._say(f"  {jn:<18} -> {res['assignment'][jn]}  "
                      f"(fit {res['fit'][jn]:.3f})")

        # 2) Derive roles from the assignment.
        roles = _role_models(res, job_names, R)
        lead, engineer, refiner = roles["lead"], roles["engineer"], roles["refiner"]
        self._say(f"  Lead     -> {lead}")
        self._say(f"  Engineer -> {engineer}")
        self._say(f"  Refiner  -> {refiner}")

        # 3) Design session: Lead + Engineer write methods/MyMethod.py.
        self._say("running design session ...")
        transcript = council_design_session(problem, lead, engineer)
        code = _extract_code(transcript)
        self._install_code(env, code)

        # 4) First dev evaluation.
        result = self._run_dev(env)
        best = self._dev_score() or 0.0
        self._say(f"initial dev score = {best:.4f}")

        # 5) Refine loop — also handles training crashes.
        for it in range(self.max_refine):
            error = self._parse_error(result)
            new_code = refine_once(refiner, problem, code, best, error_text=error)
            self._install_code(env, new_code)
            result = self._run_dev(env)
            new = self._dev_score() or best
            if error:
                self._say(f"refine {it} (crash fix) via {refiner}: "
                          f"dev {best:.4f} -> {new:.4f}")
            else:
                self._say(f"refine {it} via {refiner}: dev {best:.4f} -> {new:.4f}")
            if new <= best + 1e-6 and not error:
                break
            best, code = new, new_code

        env.execute(Action("Final Answer", {
            "final_solution": "Council (Ollama); method in methods/MyMethod.py",
            "best_score": best,
        }))
        return f"CouncilAgent finished; best dev score = {best:.4f}"
