""" CouncilAgent -- a CAMEL society for MLRC-Bench, ALL agents on Ollama, protected by AnchorBreak.

Every role connects through an Ollama instance using the OpenAI-compatible endpoint.
One gateway serves the whole heterogeneous roster: open models served locally 
for reasoning, coding, and debugging. Your capability matrix routes each role 
to the best fit.

AnchorBreak's premature convergence detection (`compute_anchor_metrics`) is
injected into the refinement loop to break out of local optima using 
counter-hypotheses.

  CAMEL society (camel.societies.RolePlaying)  -> the collaborative reasoning
  ModelFactory OPENAI_COMPATIBLE -> Ollama      -> one backend type, all models
  capability matrix + argmax                     -> which Ollama model per role
  MLRC harness (env.execute(Action(...)))        -> install + run + score + refine

HOW OLLAMA IS WIRED
  base_url = http://localhost:11434/v1  (or customize via OLLAMA_HOST)
  api_key  = "ollama" (dummy key, required by OpenAI client)
  model    = an Ollama model name, e.g. "llama3.2", "qwen2.5-coder", "gemma2"

SETUP (on your machine)
    1. Install Ollama: https://ollama.com
    2. Pull your desired models: `ollama pull llama3.2`
    3. Install python deps: `pip install camel-ai numpy`

REGISTER
  1) MLAgentBench/runner.py: from MLAgentBench.agents.agent_council import CouncilAgent
  2) run with --agent-type CouncilAgent. The council picks its Ollama models 
     internally via the matrix.

VERIFY: model ids in CAPABILITY must be pulled locally (`ollama list`).
"""

import os
import re
import sys
import json
import math
from datetime import datetime, timezone

import numpy as np

import MLAgentBench.high_level_actions as high_level_actions
from MLAgentBench.agents.agent import Agent
from MLAgentBench.schema import Action

from camel.societies import RolePlaying
from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType

# AnchorBreak integration
try:
    from anchorbreak.anchor_detector import compute_anchor_metrics
    from anchorbreak.config import AgentConfig
    from anchorbreak.schemas import ExperimentResult
except ImportError:
    print("WARNING: Could not import anchorbreak. Ensure AnchorBreak is installed or in PYTHONPATH.")
    raise

# The maximin Generalized-Assignment solver lives alongside this file; make it
# importable whether this module is run directly or imported as a package member.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task_assignment import optimize_assignment


# --------------------------------------------------------------------------- #
# Ollama connection (one gateway for every agent)                             #
# --------------------------------------------------------------------------- #
# By default Ollama binds to localhost:11434. 
# Override via OLLAMA_HOST (e.g. OLLAMA_HOST="http://my-server:11434")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

def ollama_url():
    # Ensure it uses the v1 openapi endpoint compatible with OpenAI SDK
    base = OLLAMA_HOST.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base

def ollama_token():
    """Ollama does not require an API key by default, but the OpenAI SDK 
    requires the parameter to be populated. We use a dummy string."""
    return "ollama"


# --------------------------------------------------------------------------- #
# Step 1 -- capability matrix over the Ollama roster                          #
# --------------------------------------------------------------------------- #
SKILLS = [
    "reasoning",
    "knowledge",
    "perception",
    "adaptation",
    "safety",
]

CAPABILITY = {
    # reasoning, knowledge, perception, adaptation, safety
    "llama3.2:latest":
        [0.62, 0.78, 1.00, 0.73, 0.80],

    "gemma2:latest":
        [0.90, 0.92, 0.93, 0.91, 0.88],

    "qwen2.5-coder:latest":
        [1.00, 0.95, 0.85, 0.97, 0.84],

    "mistral:latest":
        [0.87, 0.84, 0.78, 0.86, 0.82],
}

# Skill profiles for the two society roles + the refine step.
LEAD_REQ = np.array([
    0.95,
    0.85,
    0.20,
    0.80,
    0.30,
])

ENGINEER_REQ = np.array([
    0.85,
    0.50,
    0.70,
    0.85,
    0.20,
])

REFINE_REQ = np.array([
    0.80,
    0.70,
    0.20,
    0.50,
    1.00,
])

def build_matrix():
    models = list(CAPABILITY)
    M = np.array([CAPABILITY[m] for m in models], dtype=float)
    col_max = M.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1.0
    return models, M / col_max


def route(models, M, req):
    """s = M @ req ; return the best-matching model id (single-role argmax)."""
    return models[int(np.argmax(M @ req))]


# --------------------------------------------------------------------------- #
# Step 2 -- decompose the problem into jobs, then assign jobs -> models        #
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


def decompose_problem(planner_model):
    def _decompose(problem):
        agent = ChatAgent(
            system_message="You are an ML research lead who plans a project as a "
                           "small set of structured, skill-tagged subtasks.",
            model=planner_model,
        )
        prompt = (
            "Break the research problem below into 4-7 concrete subtasks needed to "
            "design AND implement a method that beats the baseline. For EACH "
            f"subtask, rate how strongly it needs each skill in {SKILLS} on a 0-1 "
            "scale, and give an importance weight in [0.5, 2.0]. Return ONLY a JSON "
            'list; each item: {"name": str, "skills": {"coding": float, "math": '
            'float, "ml_science": float, "data": float, "debugging": float}, '
            '"weight": float}.\n\nRESEARCH PROBLEM:\n' + problem
        )
        try:
            jobs = _parse_jobs_json(agent.step(prompt).msgs[0].content)
        except Exception:
            jobs = None
        return jobs or DEFAULT_JOBS
    return _decompose


def _role_models(res, job_names, R):
    out = {}
    for role, req in (("lead", LEAD_REQ), ("engineer", ENGINEER_REQ),
                      ("refiner", REFINE_REQ)):
        j = int(np.argmax(R @ req))
        out[role] = res["assignment"][job_names[j]]
    return out


# --------------------------------------------------------------------------- #
# Backends: every model is the same OpenAI-compatible backend -> Ollama       #
# --------------------------------------------------------------------------- #
def make_backend(model_id, token, temperature=0.3, max_tokens=4096):
    return ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        model_type=model_id,
        api_key=token,
        url=ollama_url(),
        model_config_dict={"temperature": temperature, "max_tokens": max_tokens},
    )


def _extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else text.strip()


# --------------------------------------------------------------------------- #
# The CAMEL society: Ollama-backed agents design + write the method           #
# --------------------------------------------------------------------------- #
def council_design_session(problem, lead_model, engineer_model, max_turns=6):
    task_prompt = (
        "Collaborate to design ONE concrete, implementable method that beats the "
        "baseline for the ML research problem below, and produce the COMPLETE "
        "contents of methods/MyMethod.py for it (conforming to the BaseMethod "
        "interface). The Engineer must give the full file in a single ```python "
        "block.\n\nRESEARCH PROBLEM:\n" + problem
    )
    session = RolePlaying(
        assistant_role_name="ML Research Engineer",
        assistant_agent_kwargs=dict(model=engineer_model),
        user_role_name="ML Research Lead",
        user_agent_kwargs=dict(model=lead_model),
        task_prompt=task_prompt,
        with_task_specify=True,
        task_specify_agent_kwargs=dict(model=lead_model),
    )
    transcript = []
    input_msg = session.init_chat()
    for _ in range(max_turns):
        assistant_resp, user_resp = session.step(input_msg)
        if assistant_resp.terminated or user_resp.terminated:
            break
        transcript.append(assistant_resp.msg.content)
        if "CAMEL_TASK_DONE" in user_resp.msg.content:
            break
        input_msg = assistant_resp.msg
    return "\n\n".join(transcript)


def counter_design_session(problem, lead_model, engineer_model, past_families, max_turns=6):
    """RolePlaying society for generating a counter-hypothesis."""
    past_str = ", ".join(set(past_families))
    task_prompt = (
        f"Collaborate to design ONE concrete, implementable method for the ML research problem below.\n"
        f"CRITICAL: We have been stuck in a local optimum using the following families of approaches: {past_str}.\n"
        f"You MUST brainstorm a completely different approach (a 'counter-hypothesis') from a different family.\n"
        "Produce the COMPLETE contents of methods/MyMethod.py for it (conforming to the BaseMethod "
        "interface). The Engineer must give the full file in a single ```python block.\n\n"
        "RESEARCH PROBLEM:\n" + problem
    )
    session = RolePlaying(
        assistant_role_name="ML Research Engineer",
        assistant_agent_kwargs=dict(model=engineer_model),
        user_role_name="ML Research Lead",
        user_agent_kwargs=dict(model=lead_model),
        task_prompt=task_prompt,
        with_task_specify=True,
        task_specify_agent_kwargs=dict(model=lead_model),
    )
    transcript = []
    input_msg = session.init_chat()
    for _ in range(max_turns):
        assistant_resp, user_resp = session.step(input_msg)
        if assistant_resp.terminated or user_resp.terminated:
            break
        transcript.append(assistant_resp.msg.content)
        if "CAMEL_TASK_DONE" in user_resp.msg.content:
            break
        input_msg = assistant_resp.msg
    
    reply = "\n\n".join(transcript)
    code = _extract_code(reply)
    
    # Classify the counter-hypothesis family
    agent = ChatAgent(
        system_message="You classify code changes into single-word categories.",
        model=lead_model,
    )
    p = f"What is the single-word family category for this approach (e.g. optimization, architecture, features)?\n```python\n{code}\n```\nOutput only the family string."
    family = agent.step(p).msgs[0].content.strip().lower()
    return family, code


def refine_once(engineer_model, problem, current_code, dev_score):
    agent = ChatAgent(
        system_message="You are a meticulous ML research engineer.",
        model=engineer_model,
    )
    prompt = (
        f"This method scored {dev_score:.4f} on the dev set for the problem:\n"
        f"{problem}\n\nCurrent methods/MyMethod.py:\n```python\n{current_code}\n```\n\n"
        "Make ONE targeted improvement (fix a bug or strengthen the method) while "
        "keeping it runnable.\n"
        "You MUST start your response with the exact line 'FAMILY: <family_name>' where <family_name> "
        "is a short string categorizing the type of change (e.g., optimization, feature_engineering, "
        "architecture, robustness, hyperparameter_tuning, interaction_modeling).\n"
        "Then provide the COMPLETE updated file as one ```python block."
    )
    reply = agent.step(prompt).msgs[0].content
    match = re.search(r"FAMILY:\s*([^\n]+)", reply, re.IGNORECASE)
    family = match.group(1).strip().lower() if match else "optimization"
    code = _extract_code(reply)
    return family, code


# --------------------------------------------------------------------------- #
# Step 4 -- the council agent (CAMEL brain over Ollama, MLRC harness hands)   #
# --------------------------------------------------------------------------- #
class CouncilAgent(Agent):
    """Capability-routed CAMEL society, every agent on Ollama, protected by AnchorBreak."""

    def __init__(self, args, env):
        super().__init__(args, env)
        self.models, self.M = build_matrix()
        self._log = os.path.join(self.log_dir, "council.log")
        self.max_refine = max(1, getattr(args, "agent_max_steps", 10) // 5)
        self.tau = float(getattr(args, "assign_tau", 0.0))   # competency floor
        self.load_cap = int(getattr(args, "assign_load_cap", 0))
        self._evals_path = os.path.join(
            getattr(args, "work_dir", "."), args.task, "output", "idea_evals.json"
        )
        self.agent_config = AgentConfig() # Use AnchorBreak defaults

    def _say(self, msg):
        print(f"[council] {msg}")
        with open(self._log, "a") as f:
            f.write(msg + "\n")

    def _install_code(self, env, code):
        target = os.path.join(env.work_dir, "methods", "MyMethod.py")
        with open(target, "w") as f:
            f.write(code.rstrip() + "\n")
        self._say(f"installed generated code -> {target}")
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

    def _create_experiment_result(self, exp_id: str, family: str, metric_value: float, best_metric: float) -> ExperimentResult:
        return ExperimentResult(
            experiment_id=exp_id,
            condition="council_agent",
            hypothesis_id=f"hyp_{exp_id}",
            family=family,
            status="completed",
            metric_name="dev_score",
            metric_value=metric_value,
            baseline_metric=best_metric,
            decision="retain" if metric_value is not None and metric_value > best_metric else "reject",
            created_at=datetime.now(timezone.utc),
        )

    # -- main loop ---------------------------------------------------------
    def run(self, env):
        problem = env.research_problem
        token = ollama_token()

        self._say(f"ollama_host={OLLAMA_HOST}  roster={self.models}")

        # 0) A planner model decomposes the problem into skill-tagged subtasks.
        planner = route(self.models, self.M, LEAD_REQ)
        self._say(f"planner -> {planner}; decomposing problem into subtasks ...")
        plan_backend = make_backend(planner, token, temperature=0.5)
        jobs = decompose_problem(plan_backend)(problem)
        job_names = [j["name"] for j in jobs]
        R = np.array([j["req"] for j in jobs], dtype=float)
        w = np.array([j["weight"] for j in jobs], dtype=float)

        # 1) Globally assign every subtask to a model
        cap = self.load_cap or max(1, math.ceil(len(jobs) / len(self.models)))
        loads = [cap] * len(self.models)
        res = optimize_assignment(self.M, self.models, R, job_names, loads, w=w, tau=self.tau)
        self._say(f"task assignment (maximin GAP): bottleneck={res['bottleneck']:.3f} "
                  f"total_fit={res['total_fit']:.3f}  load={res['load']}")

        # 2) Roles inherit models
        roles = _role_models(res, job_names, R)
        lead, engineer, refiner = roles["lead"], roles["engineer"], roles["refiner"]
        self._say(f"  Research Lead -> {lead}")
        self._say(f"  Engineer      -> {engineer}")
        self._say(f"  Refiner       -> {refiner}")

        lead_m = make_backend(lead, token, temperature=0.4)
        eng_m = make_backend(engineer, token, temperature=0.2)
        ref_m = make_backend(refiner, token, temperature=0.2)

        # 1) CAMEL society designs the method and writes the code.
        self._say("running CAMEL RolePlaying design session on Ollama ...")
        transcript = council_design_session(problem, lead_m, eng_m)
        code = _extract_code(transcript)
        self._install_code(env, code)

        # 2) Evaluate on dev.
        self._run_dev(env)
        best = self._dev_score() or 0.0
        self._say(f"initial dev score = {best:.4f}")

        # Track AnchorBreak history
        experiments = []
        past_families = ["baseline_design"]
        experiments.append(self._create_experiment_result("exp_000", "baseline_design", best, 0.0))
        counter_hypotheses_used = 0

        # 3) Refine with the routed engineer until budget stops.
        for it in range(1, self.max_refine + 1):
            family, new_code = refine_once(ref_m, problem, code, best)
            self._install_code(env, new_code)
            self._run_dev(env)
            new = self._dev_score() or best
            self._say(f"refine {it} via {refiner} [Family: {family}]: dev {best:.4f} -> {new:.4f}")
            
            exp_result = self._create_experiment_result(f"exp_{it:03d}", family, new, best)
            experiments.append(exp_result)
            past_families.append(family)

            if new > best:
                best, code = new, new_code

            # Compute anchor metrics
            metrics = compute_anchor_metrics(
                experiments,
                self.agent_config,
                metric_direction="maximize",
                counter_hypotheses_used=counter_hypotheses_used,
            )
            self._say(f"  [AnchorBreak] score={metrics.premature_convergence_score:.3f}, counter_req={metrics.counter_hypothesis_required}")
            for reason in metrics.trigger_reasons:
                self._say(f"  [AnchorBreak] trigger reason: {reason}")
            
            if metrics.counter_hypothesis_required:
                self._say(">>> Premature convergence detected! Launching counter-design session... <<<")
                
                # Restore the best code environment before branching
                self._install_code(env, code)
                
                cfamily, ccode = counter_design_session(problem, lead_m, eng_m, past_families)
                self._install_code(env, ccode)
                self._run_dev(env)
                cnew = self._dev_score() or best
                self._say(f"counter-hypothesis via {lead} & {engineer} [Family: {cfamily}]: dev {best:.4f} -> {cnew:.4f}")
                
                cexp_result = self._create_experiment_result(f"exp_{it:03d}_counter", cfamily, cnew, best)
                experiments.append(cexp_result)
                past_families.append(cfamily)
                counter_hypotheses_used += 1
                
                if cnew > best:
                    best, code = cnew, ccode
                else:
                    self._say("Counter-hypothesis did not improve score. Reverting to best code.")
                    self._install_code(env, code)

        env.execute(Action("Final Answer", {
            "final_solution": "CAMEL council on Ollama; method in methods/MyMethod.py",
            "best_score": best,
        }))
        return f"CouncilAgent finished; best dev score = {best:.4f}"
