""" CouncilAgent -- a capability-routed, multi-model agent for MLRC-Bench.

Plugs into the existing MLAgentBench harness as a new --agent-type. It implements
the 4-step "council of agents" design on top of the real environment/action API:

  Step 1  capability matrix (models x skills)           -> CAPABILITY
  Step 2  atomic task DAG    (the research-loop template) -> build_task_graph()
  Step 3  argmax routing     (s = M @ r, then argmax)      -> route()
  Step 4  execute + dev-feedback refinement loop           -> run()

WHY THIS SHAPE
--------------
MLRC-Bench evaluates *agents*: the runner calls `agent.run(env)`, and the agent
drives the loop with env.execute(Action(...)) until it submits a Final Answer.
The stock ResearchAgent uses ONE llm for every step. CouncilAgent instead routes
each step to the open-weights model that scores highest for that step's skill
profile -- e.g. the math model derives the method, the coder model writes it, the
debug model fixes it -- and then uses the dev score as feedback to refine.

HOW TO REGISTER
---------------
1) In MLAgentBench/runner.py, next to the other agent imports, add:
       from MLAgentBench.agents.agent_council import CouncilAgent
   (the runner selects the class with getattr(sys.modules[__name__], args.agent_type))
2) Run with --agent-type CouncilAgent, e.g. in launch.sh uncomment/replace:
       nohup python -u -m MLAgentBench.runner ... --agent-type CouncilAgent ...
   then:  bash launch.sh llm-merging llama3-3-70b-instruct 0 llama3-1-405b-instruct

VERIFY ON YOUR CLUSTER (interfaces I read from the repo but did not run):
  * model ids in CAPABILITY must be dispatchable by MLAgentBench/LLM.complete_text
    (open-weights paths: 'llama3-*', 'DeepSeek-*', 'huggingface/*').
  * the dev-eval JSON path (self._evals_path) -- launch.sh uses
    <work_dir>/<task>/output/idea_evals.json; adjust if your layout differs.
  * the Edit Script (AI) action arg schema (script_name, edit_instruction, save_name).
"""

import os
import json

import numpy as np

import MLAgentBench.high_level_actions as high_level_actions
from MLAgentBench.agents.agent import Agent
from MLAgentBench.schema import Action
from MLAgentBench.LLM import complete_text


# --------------------------------------------------------------------------- #
# Step 1 -- capability matrix over MLRC-Bench's OPEN-WEIGHTS model ids         #
# --------------------------------------------------------------------------- #
# Skills are chosen to (a) discriminate between your models and (b) map onto the
# research-loop tasks below. Swap in skills/numbers that fit your actual models.
# IMPORTANT: numbers are placeholders -- replace with measured per-skill scores
# (e.g. HumanEval/MBPP -> coding, GSM8K/MATH -> math, a held-out ML eval, etc.).
SKILLS = ["coding", "math", "ml_science", "data", "debugging"]

CAPABILITY = {
    #                          coding  math  ml_sci  data  debug
    "llama3-3-70b-instruct":  [0.78,  0.74,  0.80,  0.76,  0.75],
    "llama3-1-405b-instruct": [0.85,  0.82,  0.88,  0.84,  0.80],
    "DeepSeek-R1":            [0.88,  0.92,  0.85,  0.80,  0.86],
    # Optional, if you serve it via the huggingface/ or a vLLM endpoint in LLM.py:
    # "huggingface/Qwen/Qwen2.5-Coder-32B-Instruct": [0.93, 0.70, 0.66, 0.78, 0.90],
}


def build_matrix():
    """Return (models, M) where M is (n_models x n_skills), column-normalized."""
    models = list(CAPABILITY)
    M = np.array([CAPABILITY[m] for m in models], dtype=float)
    col_max = M.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1.0
    return models, M / col_max          # normalize so no single skill dominates


# --------------------------------------------------------------------------- #
# Step 2 -- the atomic task DAG (research-loop template)                       #
# --------------------------------------------------------------------------- #
def _vec(**kw):
    v = np.zeros(len(SKILLS))
    for k, val in kw.items():
        v[SKILLS.index(k)] = val
    return v


# kind: how the step is executed -- "reason" (LLM only), "edit" (writes the
# method via Edit Script (AI)), or "exec" (runs main.py through the env).
TASKS = [
    dict(id="understand", kind="reason", deps=(),
         req=_vec(ml_science=0.7, data=0.5),
         desc="Read the research problem and data; summarize the goal, the I/O "
              "format, the evaluation metric, and the BaseMethod interface."),
    dict(id="propose", kind="reason", deps=("understand",),
         req=_vec(ml_science=0.9, math=0.6),
         desc="Propose one concrete, implementable method that should beat the "
              "baseline. State the algorithm and the exact change to MyMethod."),
    dict(id="implement", kind="edit", deps=("propose",),
         req=_vec(coding=0.95, math=0.4),
         desc="Implement the proposed method in methods/MyMethod.py, conforming "
              "to the BaseMethod interface. Keep it runnable end to end."),
    dict(id="evaluate", kind="exec", deps=("implement",),
         req=_vec(coding=0.5, data=0.4),
         desc="Run dev evaluation: python main.py -m my_method -p dev."),
]

# steps used by the refinement loop (Step 4 feedback)
REFINE_REQ = _vec(coding=0.8, debugging=0.95)


def levels(tasks):
    """Longest-path layering -> list of levels; tasks in a level have no
    inter-dependencies. (Execution stays sequential -- see note in run().)"""
    by_id = {t["id"]: t for t in tasks}
    depth = {}

    def d(tid, stack):
        if tid in depth:
            return depth[tid]
        if tid in stack:
            raise ValueError(f"cycle at {tid}")
        deps = by_id[tid]["deps"]
        depth[tid] = 0 if not deps else 1 + max(d(p, stack | {tid}) for p in deps)
        return depth[tid]

    for t in tasks:
        d(t["id"], frozenset())
    out = [[] for _ in range(max(depth.values()) + 1)]
    for tid, lv in depth.items():
        out[lv].append(by_id[tid])
    return out


# --------------------------------------------------------------------------- #
# Step 3 -- argmax routing                                                     #
# --------------------------------------------------------------------------- #
def route(models, M, req):
    """s = M @ req ; return (best_model, score, full_breakdown)."""
    s = M @ req
    i = int(np.argmax(s))
    return models[i], float(s[i]), {m: float(v) for m, v in zip(models, s)}


# --------------------------------------------------------------------------- #
# Step 4 -- the council agent                                                  #
# --------------------------------------------------------------------------- #
class CouncilAgent(Agent):
    """Capability-routed multi-model agent. Overrides only run()."""

    def __init__(self, args, env):
        super().__init__(args, env)
        self.models, self.M = build_matrix()
        self._log = os.path.join(self.log_dir, "council.log")
        # budget: translate the harness step budget into refinement iterations
        self.max_refine = max(1, getattr(args, "agent_max_steps", 10) // 5)
        self._evals_path = os.path.join(
            getattr(args, "work_dir", "."), args.task, "output", "idea_evals.json"
        )

    # -- helpers -----------------------------------------------------------
    def _say(self, msg):
        print(f"[council] {msg}")
        with open(self._log, "a") as f:
            f.write(msg + "\n")

    def _think(self, model, prompt):
        """A pure-reasoning step: call the routed model, return its text."""
        return complete_text(prompt, log_file=self._log, model=model,
                             temperature=0.5)

    def _edit_method(self, env, model, instruction):
        """Implement/refine methods/MyMethod.py with the routed model.

        Edit Script (AI) uses a single GLOBAL edit model, so we point it at the
        routed specialist for the duration of this edit. The action also enforces
        read-only files, so it can only touch methods/."""
        high_level_actions.EDIT_SCRIPT_MODEL = model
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
        """Best dev performance recorded by the benchmark, or None."""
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
        ctx = {}   # task_id -> the text/observation it produced

        # Route every task up front so the assignment is auditable in the log.
        plan = {t["id"]: route(self.models, self.M, t["req"]) for t in TASKS}
        self._say(f"skills={SKILLS}  models={self.models}")
        for tid, (m, sc, _bd) in plan.items():
            self._say(f"  route {tid:<11} -> {m:<22} (match {sc:.3f})")

        # NOTE on parallelism: tasks in the same level COULD run together, but
        # env.execute mutates the shared workspace and is not thread-safe. Only
        # pure-reasoning ("reason") tasks are safe to thread (they just call
        # complete_text). We keep execution sequential by topological level here;
        # thread the "reason"-only levels if you want the speedup.
        for level in levels(TASKS):
            for t in level:
                model = plan[t["id"]][0]
                upstream = "\n\n".join(f"### {k}\n{v}" for k, v in ctx.items())

                if t["kind"] == "reason":
                    prompt = (f"You are one member of a research council.\n"
                              f"Research Problem:\n{problem}\n\n"
                              f"Work so far:\n{upstream or '(none)'}\n\n"
                              f"Your task: {t['desc']}")
                    ctx[t["id"]] = self._think(model, prompt)

                elif t["kind"] == "edit":
                    instruction = (f"{t['desc']}\n\nDesign to implement:\n"
                                   f"{ctx.get('propose', '')}")
                    ctx[t["id"]] = self._edit_method(env, model, instruction)

                elif t["kind"] == "exec":
                    ctx[t["id"]] = self._run_dev(env)

                self._say(f"done {t['id']} via {model}")

        # ---- Step 4 feedback loop: refine until dev stops improving / budget --
        best = self._dev_score() or 0.0
        self._say(f"initial dev score = {best:.4f}")
        for it in range(self.max_refine):
            model, sc, _ = route(self.models, self.M, REFINE_REQ)   # debug specialist
            instruction = (
                "The current methods/MyMethod.py produced a dev score of "
                f"{best:.4f}. Diagnose why it underperforms or errors, then make a "
                "single targeted improvement (fix a bug, or adjust the method). "
                "Keep it runnable. Do not touch read-only files.\n\n"
                f"Original design:\n{ctx.get('propose', '')}"
            )
            self._edit_method(env, model, instruction)
            self._run_dev(env)
            new = self._dev_score() or best
            self._say(f"refine {it} via {model}: dev {best:.4f} -> {new:.4f}")
            if new <= best + 1e-6:        # no improvement -> stop spending budget
                break
            best = new

        env.execute(Action("Final Answer", {
            "final_solution": "council-routed method (see methods/MyMethod.py)",
            "best_score": best,
        }))
        return f"CouncilAgent finished; best dev score = {best:.4f}"
