""" CouncilAgent -- a CAMEL society for MLRC-Bench, ALL agents on Vertex AI.

Every role connects through Google Cloud Vertex AI's OpenAI-compatible endpoint,
authenticated with GCP Application Default Credentials (ADC) -- not an API key.
One gateway serves the whole heterogeneous roster: Gemini (google/gemini-*) for
reasoning, and open models from Model Garden as managed APIs (DeepSeek, Llama)
for coding/debugging. Your capability matrix routes each role to the best fit.
(This replaces the earlier AI-Studio-Gemini + local-SGLang backends; SGLang is
no longer needed because Model Garden serves the open models.)

  CAMEL society (camel.societies.RolePlaying)  -> the collaborative reasoning
  ModelFactory OPENAI_COMPATIBLE -> Vertex      -> one backend type, all models
  capability matrix + argmax                     -> which Vertex model per role
  MLRC harness (env.execute(Action(...)))        -> install + run + score + refine

HOW VERTEX IS WIRED
  base_url = https://{LOCATION}-aiplatform.googleapis.com/v1/projects/{PROJECT}
             /locations/{LOCATION}/endpoints/openapi
  api_key  = a GCP ADC access token (Bearer), fetched fresh at run() start
  model    = a Vertex publisher id, e.g. "google/gemini-2.5-pro",
             "deepseek-ai/deepseek-v3.1-maas", "meta/llama3-405b-instruct-maas"

SETUP (on your cluster / Colab)
    pip install camel-ai google-auth numpy
    gcloud services enable aiplatform.googleapis.com
    gcloud auth application-default login          # or a service-account JSON via
                                                   # GOOGLE_APPLICATION_CREDENTIALS
    # IAM: the principal needs roles/aiplatform.user on the project
    export GOOGLE_CLOUD_PROJECT=your-project-id
    export GOOGLE_CLOUD_LOCATION=us-central1       # a region that hosts your models

TOKEN LIFETIME: ADC access tokens expire ~1h. We fetch one per run(), which
covers a normal council run. For runs that may exceed an hour, use the LiteLLM
route instead (model ids "vertex_ai/..."; CAMEL has ModelPlatformType.LITELLM),
which refreshes credentials automatically.

REGISTER
  1) MLAgentBench/runner.py: from MLAgentBench.agents.agent_council import CouncilAgent
  2) run with --agent-type CouncilAgent. The MODEL / IDEA launch args feed the
     HARNESS's own edit + feedback LLMs (harness-dispatchable, e.g. Bedrock);
     the council picks its Vertex models internally via the matrix.
     bash launch.sh llm-merging llama3-3-70b-instruct 0 llama3-1-405b-instruct

VERIFY: model ids in CAPABILITY must be available to your project/region
(Model Garden -> Enable for MaaS). The dev-eval JSON path follows launch.sh.
"""

import os
import re
import sys
import json
import math

import numpy as np

import MLAgentBench.high_level_actions as high_level_actions
from MLAgentBench.agents.agent import Agent
from MLAgentBench.schema import Action

from camel.societies import RolePlaying
from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType

# The maximin Generalized-Assignment solver lives alongside this file; make it
# importable whether this module is run directly or imported as a package member.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task_assignment import optimize_assignment


# --------------------------------------------------------------------------- #
# Vertex AI connection (one gateway for every agent)                          #
# --------------------------------------------------------------------------- #
VERTEX_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("VERTEX_PROJECT")
VERTEX_LOCATION = (os.getenv("GOOGLE_CLOUD_LOCATION")
                   or os.getenv("VERTEX_LOCATION") or "us-central1")


def vertex_url():
    return (f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
            f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/endpoints/openapi")


def vertex_token():
    """A fresh ADC access token used as the Bearer key. Expires ~1h, so we fetch
    one per run(). Requires `gcloud auth application-default login` or a service
    account via GOOGLE_APPLICATION_CREDENTIALS."""
    from google.auth import default
    import google.auth.transport.requests
    creds, _ = default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(google.auth.transport.requests.Request())
    return creds.token


# --------------------------------------------------------------------------- #
# Step 1 -- capability matrix over the Vertex roster                          #
# --------------------------------------------------------------------------- #
# All ids are Vertex publisher/model strings reachable through the OpenAI
# endpoint. Numbers are placeholders with DISTINCT PEAKS so the roles spread
# across models. Replace with measured per-skill scores.
SKILLS = ["coding", "math", "ml_science", "data", "debugging"]
CAPABILITY = {
    #                                                    coding  math  ml_sci  data  debug
    "google/gemini-3.1-pro":                            [0.85,  0.92,  0.95,  0.88,  0.84],  # reasoner
    "deepseek-ai/deepseek-v3.2-maas":                   [0.93,  0.90,  0.80,  0.78,  0.88],  # coder/math
    "meta/llama-4-maverick-17b-128e-instruct-maas":     [0.82,  0.80,  0.84,  0.82,  0.92],  # debug/generalist
    "google/gemini-3-flash":                            [0.88,  0.78,  0.82,  0.84,  0.86],  # fast fallback
}

# Skill profiles for the two society roles + the refine step.
LEAD_REQ = np.array([0.0, 0.6, 0.9, 0.3, 0.0])       # ml_science + math   -> designer
ENGINEER_REQ = np.array([0.95, 0.0, 0.0, 0.0, 0.3])  # coding + debugging  -> builder
REFINE_REQ = np.array([0.3, 0.0, 0.0, 0.0, 0.95])    # debugging-dominant  -> fixer


def build_matrix():
    models = list(CAPABILITY)
    M = np.array([CAPABILITY[m] for m in models], dtype=float)
    col_max = M.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1.0
    return models, M / col_max          # column-normalize so no skill dominates


def route(models, M, req):
    """s = M @ req ; return the best-matching model id (single-role argmax)."""
    return models[int(np.argmax(M @ req))]


# --------------------------------------------------------------------------- #
# Step 2 -- decompose the problem into jobs, then assign jobs -> models        #
# A planner model breaks the research problem into subtasks (each a skill-     #
# requirement vector); optimize_assignment then routes ALL of them at once as  #
# a maximin Generalized Assignment, so the worst-served subtask is protected   #
# and no model is overloaded past its cap. Roles fall out of that assignment.  #
# --------------------------------------------------------------------------- #
# Used only if the planner's JSON can't be parsed -- keeps a run from crashing.
DEFAULT_JOBS = [
    {"name": "method_design", "req": [0.0, 0.6, 0.9, 0.2, 0.0], "weight": 1.5},
    {"name": "data_pipeline", "req": [0.3, 0.0, 0.2, 0.9, 0.1], "weight": 1.0},
    {"name": "model_impl",    "req": [0.9, 0.1, 0.3, 0.1, 0.3], "weight": 1.2},
    {"name": "training_loop", "req": [0.8, 0.2, 0.2, 0.2, 0.6], "weight": 1.0},
    {"name": "eval_metrics",  "req": [0.3, 0.4, 0.6, 0.7, 0.1], "weight": 1.0},
    {"name": "debug_and_fix", "req": [0.5, 0.0, 0.0, 0.1, 0.95], "weight": 1.3},
]


def _parse_jobs_json(text):
    """Pull the first JSON array out of the planner's reply and coerce each item
    into {name, req (len SKILLS), weight}. Returns None on any malformed input."""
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
        if sum(req) == 0:                       # a job needing no skill is useless
            continue
        weight = min(2.0, max(0.5, float(item.get("weight", 1.0))))
        jobs.append({"name": str(item.get("name", "job"))[:40],
                     "req": req, "weight": weight})
    return jobs or None


def decompose_problem(planner_model):
    """Returns a callable that asks `planner_model` to break the problem into a
    structured list of subtasks. Falls back to DEFAULT_JOBS if parsing fails."""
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
        except Exception:                       # noqa: BLE001 -- never crash a run
            jobs = None
        return jobs or DEFAULT_JOBS
    return _decompose


def _role_models(res, job_names, R):
    """Derive the society's three execution roles from the optimized assignment:
    each archetype (designer / builder / fixer) inherits the model assigned to
    the subtask whose skill profile best matches it."""
    out = {}
    for role, req in (("lead", LEAD_REQ), ("engineer", ENGINEER_REQ),
                      ("refiner", REFINE_REQ)):
        j = int(np.argmax(R @ req))
        out[role] = res["assignment"][job_names[j]]
    return out


# --------------------------------------------------------------------------- #
# Backends: every model is the same OpenAI-compatible backend -> Vertex        #
# --------------------------------------------------------------------------- #
def make_backend(model_id, token, temperature=0.3, max_tokens=4096):
    """A CAMEL backend that talks to Vertex AI's OpenAI-compatible endpoint."""
    return ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        model_type=model_id,                 # Vertex publisher id
        api_key=token,                       # GCP ADC access token (Bearer)
        url=vertex_url(),                    # the Vertex openapi endpoint
        model_config_dict={"temperature": temperature, "max_tokens": max_tokens},
    )


def _extract_code(text):
    """Pull the last ```python ...``` block; fall back to the whole text."""
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else text.strip()


# --------------------------------------------------------------------------- #
# The CAMEL society: two Vertex-backed agents design + write the method        #
# --------------------------------------------------------------------------- #
def council_design_session(problem, lead_model, engineer_model, max_turns=6):
    """RolePlaying society; returns the transcript. Lead steers, Engineer writes
    the full methods/MyMethod.py. Each role is a different Vertex model."""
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


def refine_once(engineer_model, problem, current_code, dev_score):
    """A single Vertex-backed engineer improves the file given its dev score."""
    agent = ChatAgent(
        system_message="You are a meticulous ML research engineer.",
        model=engineer_model,
    )
    prompt = (
        f"This method scored {dev_score:.4f} on the dev set for the problem:\n"
        f"{problem}\n\nCurrent methods/MyMethod.py:\n```python\n{current_code}\n```\n\n"
        "Make ONE targeted improvement (fix a bug or strengthen the method) while "
        "keeping it runnable. Return the COMPLETE updated file as one ```python block."
    )
    return _extract_code(agent.step(prompt).msgs[0].content)


# --------------------------------------------------------------------------- #
# Step 4 -- the council agent (CAMEL brain over Vertex, MLRC harness hands)     #
# --------------------------------------------------------------------------- #
class CouncilAgent(Agent):
    """Capability-routed CAMEL society, every agent on Vertex AI. Overrides run()."""

    def __init__(self, args, env):
        super().__init__(args, env)
        self.models, self.M = build_matrix()
        self._log = os.path.join(self.log_dir, "council.log")
        self.max_refine = max(1, getattr(args, "agent_max_steps", 10) // 5)
        self.tau = float(getattr(args, "assign_tau", 0.0))   # competency floor
        # Per-agent job cap. 0 => auto (even split, favors spreading work across
        # the roster). Raise it to let the optimizer concentrate on top models.
        self.load_cap = int(getattr(args, "assign_load_cap", 0))
        self._evals_path = os.path.join(
            getattr(args, "work_dir", "."), args.task, "output", "idea_evals.json"
        )

    def _say(self, msg):
        print(f"[council] {msg}")
        with open(self._log, "a") as f:
            f.write(msg + "\n")

    def _install_code(self, env, code):
        """Write the council-designed code into methods/MyMethod.py via the harness.
        Edit Script (AI) keeps read-only enforcement + logging; the harness edit
        model just transcribes the code verbatim."""
        instruction = ("Replace the ENTIRE contents of this file with the following "
                       "implementation, verbatim, with no extra commentary:\n\n"
                       f"```python\n{code}\n```")
        return env.execute(Action("Edit Script (AI)", {
            "script_name": "methods/MyMethod.py",
            "edit_instruction": instruction,
            "save_name": "methods/MyMethod.py",
        }))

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

    # -- main loop ---------------------------------------------------------
    def run(self, env):
        problem = env.research_problem
        if not VERTEX_PROJECT:
            raise RuntimeError("Set GOOGLE_CLOUD_PROJECT (+ GOOGLE_CLOUD_LOCATION) and "
                               "run `gcloud auth application-default login` for Vertex.")
        token = vertex_token()       # one fresh ADC token for this run

        self._say(f"vertex={VERTEX_PROJECT}/{VERTEX_LOCATION}  roster={self.models}")

        # 0) A planner model decomposes the problem into skill-tagged subtasks.
        planner = route(self.models, self.M, LEAD_REQ)   # strongest reasoner plans
        self._say(f"planner -> {planner}; decomposing problem into subtasks ...")
        plan_backend = make_backend(planner, token, temperature=0.5)
        jobs = decompose_problem(plan_backend)(problem)
        job_names = [j["name"] for j in jobs]
        R = np.array([j["req"] for j in jobs], dtype=float)
        w = np.array([j["weight"] for j in jobs], dtype=float)

        # 1) Globally assign every subtask to a model: maximin GAP over the
        #    capability matrix, capacity-capped so the load spreads. The worst-
        #    served subtask's fit (the bottleneck) is maximized.
        cap = self.load_cap or max(1, math.ceil(len(jobs) / len(self.models)))
        loads = [cap] * len(self.models)                 # m*cap >= #jobs => feasible
        res = optimize_assignment(self.M, self.models, R, job_names, loads,
                                  w=w, tau=self.tau)
        self._say(f"task assignment (maximin GAP): bottleneck={res['bottleneck']:.3f} "
                  f"total_fit={res['total_fit']:.3f}  load={res['load']}")
        for jn in job_names:
            self._say(f"    {jn:<18} -> {res['assignment'][jn]}  "
                      f"(fit {res['fit'][jn]:.3f})")

        # 2) The society's three execution roles inherit the models that the
        #    optimizer assigned to the most design-/build-/fix-like subtasks.
        roles = _role_models(res, job_names, R)
        lead, engineer, refiner = roles["lead"], roles["engineer"], roles["refiner"]
        self._say(f"  Research Lead -> {lead}")
        self._say(f"  Engineer      -> {engineer}")
        self._say(f"  Refiner       -> {refiner}")

        lead_m = make_backend(lead, token, temperature=0.4)
        eng_m = make_backend(engineer, token, temperature=0.2)
        ref_m = make_backend(refiner, token, temperature=0.2)

        # 1) CAMEL society designs the method and writes the code.
        self._say("running CAMEL RolePlaying design session on Vertex ...")
        transcript = council_design_session(problem, lead_m, eng_m)
        code = _extract_code(transcript)
        self._install_code(env, code)

        # 2) Evaluate on dev.
        self._run_dev(env)
        best = self._dev_score() or 0.0
        self._say(f"initial dev score = {best:.4f}")

        # 3) Refine with the routed engineer until dev stops improving / budget.
        for it in range(self.max_refine):
            new_code = refine_once(ref_m, problem, code, best)
            self._install_code(env, new_code)
            self._run_dev(env)
            new = self._dev_score() or best
            self._say(f"refine {it} via {refiner}: dev {best:.4f} -> {new:.4f}")
            if new <= best + 1e-6:        # no improvement -> stop spending budget
                break
            best, code = new, new_code

        env.execute(Action("Final Answer", {
            "final_solution": "CAMEL council on Vertex AI; method in methods/MyMethod.py",
            "best_score": best,
        }))
        return f"CouncilAgent finished; best dev score = {best:.4f}"