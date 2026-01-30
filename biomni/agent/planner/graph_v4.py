import json, re, os, datetime
from typing import List, TypedDict, Optional, Literal, Dict, Any, cast

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, AnyMessage
from langgraph.constants import END, START
from langgraph.graph import StateGraph

from biomni.config import default_config
from biomni.agent.planner.state import PlannerState, PlanStep
from biomni.helpers.utils import safe_json_loads
from biomni.llm import SourceType, get_llm
from biomni.utils import pretty_print

# ---------------------------------------------------------------------
# constants / prompts
# ---------------------------------------------------------------------

MAX_RETRY_PER_STEP = 3

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The idea statement"},
                    "rationale": {"type": "string", "description": "Reasoning for why this idea is plausible"}
                },
                "required": ["text", "rationale"]
            }
        },
        "reasoning": {"type": "string", "description": "Explanation of the generation approach"},
        "baseline_summary": {
            "type": "string",
            "description": "Summary of the baseline code understanding; MUST include the numbered checklist with [ ]/[✓]/[✗]"
        }
    },
    "required": ["hypotheses", "reasoning"]
}

PLANNING_SYSTEM_PROMPT = """
You are a helpful biomedical assistant assigned with the task of problem-solving.
Given a task, make a plan first as a numbered checklist with checkboxes:
1. [ ] First step
2. [ ] Second step
3. [ ] Third step

Rules:
- Be specific and actionable; include concrete paths/parameters where possible.
- Do NOT invent steps after planning; the checklist is the contract.
- If a step fails in feedback, you may revise/add steps in later rounds.
"""

PARSE_SYS = """
You are a strict JSON checklist extractor.

From the INPUT plan text:
1. Identify only steps of the form:
   N. [ ] text
   N. [✓] text
   N. [✗] text

2. Immediately following bullet lines beginning with "-" or "•"
   must be appended to the same step (joined by "\n").

3. Classify each extracted step into EXACTLY one of:
   - "preprocess"
   - "evaluate"
   - "other"

4. Your output MUST be:
   - NO explanations
   - NO prose
   - NO markdown (except code fences)
   - ONLY a fenced JSON code block:

```json
[
  {
    "i": <int>, 
    "m": "<one of: ' ', '✓', '✗'>",
    "t": "<full merged text>",
    "kind": "<preprocess|evaluate|other>"
  },
  ...
]
"""

# ---------------------------------------------------------------------
# TypedDicts for intermediate IO
# ---------------------------------------------------------------------

class StepFeedback(TypedDict, total=False):
    step_idx: int
    mark: Literal["✓", "✗"]
    message: str

# ---------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------

def _llm():
    """Get LLM instance for Planner agent using config."""
    llm_config = default_config.get_agent_llm_config("planner")
    kwargs = llm_config.to_kwargs()
    kwargs["stop_sequences"] = ["</execute>", "</solution>"]
    return get_llm(**kwargs)

# ---------------------------------------------------------------------
# scratchpad helpers
# ---------------------------------------------------------------------

_CHECKLINE = re.compile(r'^\s*\d+\.\s*\[(?: |✓|✗)\]\s*', re.M)

def _latest_human(state: PlannerState) -> str:
    for m in reversed(state.get("scratchpad", [])):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return "Plan the preprocessing pipeline with maximal data retention."


def _propose_plan_from_query(query: str) -> str:
    schema_hint = json.dumps(OUTPUT_SCHEMA, ensure_ascii=False)
    prompt = (
        PLANNING_SYSTEM_PROMPT
        + "\n\nYou MUST respond with JSON that conforms to this JSON schema:\n"
        + schema_hint
        + "\n- Put the numbered checklist (with [ ]/[✓]/[✗]) inside baseline_summary.\n"
        + "- Do not invent extra top-level keys.\n"
    )
    resp = _llm().invoke([SystemMessage(content=prompt), HumanMessage(content=query)])
    return str(resp.content).strip()

def _extract_baseline(plan_text: str) -> str:
    obj = safe_json_loads(plan_text)
    if isinstance(obj, dict):
        return str(obj.get("baseline_summary", "")) or plan_text
    return plan_text

def _parse_plan_via_llm(plan_text: str) -> List[Dict[str, Any]]:
    snippet = _extract_baseline(plan_text)
    if not snippet.strip():
        return []

    resp = _llm().invoke([
        SystemMessage(content=PARSE_SYS),
        HumanMessage(content=snippet),
    ])
    arr = safe_json_loads(str(resp.content).strip())
    if not isinstance(arr, list):
        return []

    out = []
    for s in arr:
        if not isinstance(s, dict):
            continue
        i, m, t, k = s.get("i"), s.get("m", " "), s.get("t", ""), s.get("kind", "other")
        if isinstance(i, int) and isinstance(m, str) and isinstance(t, str):
            out.append({"i": i, "m": m[:1], "t": t, "kind": k})
    return out

def _first_open_index(steps: List[Dict[str, Any]]) -> Optional[int]:
    for idx, s in enumerate(steps):
        if s.get("m", " ") == " ":
            return idx
    return None

# nodes
def _entry_identity(state: PlannerState) -> Dict[str, Any]:
    return {}

def _entry_route(state: PlannerState) -> Literal["need_plan", "have_plan_need_update"]:
    steps = state.get("steps")
    if not steps:
        return "need_plan"
    return "have_plan_need_update"

def propose_plan(state: PlannerState) -> Dict[str, Any]:
    human_text = _latest_human(state)
    plan_text = _propose_plan_from_query(human_text)
    # 把原始 plan_text 记到 scratchpad + state
    plan_msg = AIMessage(content=plan_text)
    return {
        "scratchpad": [plan_msg],
        "plan_text": plan_text,
        "plan_status": "planning",
        "is_valid_research_step": None,
        "steps": [],
        "step_retry_counts": {},
        "last_feedback": None,
    }
    
def parse_plan(state: PlannerState) -> Dict[str, Any]:
    plan_text = state.get("plan_text") or ""
    raw_steps = _parse_plan_via_llm(plan_text)

    steps: List[PlanStep] = []
    for s in raw_steps:
        steps.append({
            "i": int(s["i"]),
            # 初始都当作未执行
            "m": " ",
            "t": s.get("t", ""),
            "kind": s.get("kind", "other"),
        })

    log = AIMessage(content=f"[Planner] Parsed {len(steps)} steps from plan.")

    # 解析完成后，进入执行态
    return {
        "steps": steps,
        "plan_status": "executing",
        "step_retry_counts": {},
        "last_feedback": None,
        "scratchpad": [log],
    }

def split_tasks(state: PlannerState) -> Dict[str, Any]:
    steps: List[PlanStep] = state.get("steps", []) or []
    if not steps:
        log = AIMessage(content="[Planner] No steps to split; skipping.")
        return {"scratchpad": [log]}

    # 可选：统计一下不同 kind 的数量，方便 Orchestrator 做路由
    n_pre = sum(1 for s in steps if s["kind"] == "preprocess")
    n_eval = sum(1 for s in steps if s["kind"] == "evaluate")
    n_other = sum(1 for s in steps if s["kind"] == "other")

    log = AIMessage(
        content=(
            f"[Planner] Split tasks by kind: "
            f"preprocess={n_pre}, evaluate={n_eval}, other={n_other}."
        )
    )

    return {
        "steps": steps,
        "scratchpad": [log],
        # 仍然保持 plan_status="executing"
    }

def update_step_from_feedback(state: PlannerState) -> Dict[str, Any]:
    steps: List[PlanStep] = state.get("steps", []) or []
    fb: Optional[StepFeedback] = state.get("last_feedback")
    retry_counts = dict(state.get("step_retry_counts") or {})
    status: Literal["planning", "executing", "completed", "failed"] = state.get(
        "plan_status", "executing"
    )

    if not fb:
        return {
            "steps": steps,
            "step_retry_counts": retry_counts,
            "plan_status": status,
            "last_feedback": None,
        }

    idx = fb.get("step_idx", -1)
    mark = fb.get("mark", "✗")
    msg = fb.get("message", "")
    completed_idxs = fb.get("completed_idxs", [])

    if idx < 0 or idx >= len(steps):
        log_msg = AIMessage(
            content=f"[Planner] Invalid feedback index: {idx}, plan aborted."
        )
        return {
            "steps": steps,
            "step_retry_counts": retry_counts,
            "plan_status": "failed",
            "last_feedback": None,
            "scratchpad": [log_msg],
        }
    
    for c in completed_idxs:
        if 0 <= c < len(steps):
            steps[c]["m"] = "✓"
            retry_counts[c] = retry_counts.get(c, 0)

    prev_cnt = retry_counts.get(idx, 0)

    if mark == "✓":
        steps[idx]["m"] = "✓"
        retry_counts[idx] = prev_cnt
        status = "executing"
        log = f"[Planner] Step {idx+1} marked as SUCCESS. {msg}"
    else:
        steps[idx]["m"] = "✗"
        retry_counts[idx] = prev_cnt + 1
        if retry_counts[idx] >= MAX_RETRY_PER_STEP:
            status = "failed"
            log = (
                f"[Planner] Step {idx+1} FAILED (try={retry_counts[idx]}/{MAX_RETRY_PER_STEP}), aborting plan. {msg}"
            )
        else:
            status = "executing"
            log = (
                f"[Planner] Step {idx+1} FAILED (try={retry_counts[idx]}/{MAX_RETRY_PER_STEP}). {msg}"
            )

    log_msg = AIMessage(content=log)

    return {
        "steps": steps,
        "step_retry_counts": retry_counts,
        "plan_status": status,
        "last_feedback": None,
        "scratchpad": [log_msg],
    }

def choose_next_step(state: PlannerState) -> Dict[str, Any]:
    steps: List[PlanStep] = state.get("steps", []) or []
    status: Literal["planning", "executing", "completed", "failed"] = state.get(
        "plan_status", "executing"
    )
    retry_counts: Dict[int, int] = state.get("step_retry_counts", {}) or {}

    if status == "failed":
        msg = AIMessage(content="[Planner] Plan failed. No further steps.")
        return {
            "next_step_idx": -1,
            "next_step_hint": "Plan failed.",
            "plan_status": "failed",
            "scratchpad": [msg],
        }
    # 优先处理失败的步骤（含kind错误等执行失败）
    failed_indices = [idx for idx, s in enumerate(steps) if s.get("m") == "✗"]
    if failed_indices:
        idx = failed_indices[0]
        tries = retry_counts.get(idx, 0)
        if tries >= MAX_RETRY_PER_STEP:
            msg = AIMessage(content=f"[Planner] Step {idx+1} exceeded retry limit; plan failed.")
            return {
                "next_step_idx": -1,
                "next_step_hint": "Retry limit exceeded. Replan required.",
                "plan_status": "failed",
                "scratchpad": [msg],
            }
        hint = steps[idx]["t"].splitlines()[0]
        msg = AIMessage(content=f"[NextStep] retry idx={idx}, hint={hint}")
        return {
            "next_step_idx": idx,
            "next_step_hint": hint,
            "plan_status": "executing",
            "scratchpad": [msg],
        }
    # 其次选择第一个未执行的步骤
    open_idx = _first_open_index(steps)
    if open_idx is None:
        msg = AIMessage(content="[Planner] All steps completed.")
        return {
            "next_step_idx": len(steps),
            "next_step_hint": "All steps completed.",
            "plan_status": "completed",
            "scratchpad": [msg],
        }

    hint = steps[open_idx]["t"].splitlines()[0]
    msg = AIMessage(content=f"[NextStep] idx={open_idx}, hint={hint}")

    return {
        "next_step_idx": open_idx,
        "next_step_hint": hint,
        "plan_status": "executing",
        "scratchpad": [msg],
    }

def build_planner_workflow():
    g = StateGraph(PlannerState)

    g.add_node("entry", _entry_identity)
    g.add_node("propose_plan", propose_plan)
    g.add_node("parse_plan", parse_plan)
    g.add_node("split_tasks", split_tasks)
    g.add_node("update_from_feedback", update_step_from_feedback)
    g.add_node("choose_next_step", choose_next_step)

    # 入口：根据是否已有 steps / feedback 路由
    g.add_conditional_edges(
        "entry",
        _entry_route,
        {
            "need_plan": "propose_plan",
            "have_plan_need_update": "update_from_feedback",
        },
    )

    g.add_edge("propose_plan", "parse_plan")
    g.add_edge("parse_plan", "split_tasks")
    g.add_edge("split_tasks", "choose_next_step")

    # 反馈路径：根据 executor 返回的 mark 更新，再选下一步
    g.add_edge("update_from_feedback", "choose_next_step")

    g.add_edge(START, "entry")
    g.add_edge("choose_next_step", END)

    return g.compile().with_config({"tags": ["biomni-planner-v3-with-feedback"]})

if __name__ == "__main__":
    from pprint import pprint
    planner = build_planner_workflow()
    def run_case(name, parload):
        print(f"=== Running case: {name} ===")
        res = planner.invoke(parload)
        # pretty_print(res)
        pprint(res['steps'])

    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base_path = "/home/bingxing2/ailab/raojiyong/datasets/SC_data"

    user_query = f"""
Plan and execute a complete preprocessing AND evaluation workflow for the spatial transcriptomics dataset
(human dorsolateral prefrontal cortex) for downstream clustering with MAXIMAL data retention.

Phase 1 (preprocess): 
- Preprocess the raw data at [{base_path}/DLPFC151676.h5ad], and save as DLPFC151676_process_{current_datetime}.h5ad

Phase 2 (evaluation):
- Using the preprocessed file, run evaluation tool with the following JSON args:
{{
  "data_path": "{base_path}/DLPFC151676_process_{current_datetime}.h5ad",
  "ground_truth_col": "Ground_Truth",
  "n_clusters": 7,
  "n_epochs": 500,
  "rad_cutoff": 150,
  "random_state": 2025,
  "n_init": 20
}}
- Append evaluation summary, including ARI value and any generated artifact/plots.
- Try to achieve ARI > 0.6

Output Sections (order):
1. Confirmation lines
2. Processed file path
3. Evaluation summary + ARI value + any artifact/plots
"""
    # run_case(
    #     "generate_plan",
    #     {"scratchpad": [HumanMessage(content=user_query)]},
    # )
    # 2) 空 steps（入口路由应触发新 plan）
    # run_case(
    #     "empty_steps",
    #     {"scratchpad": [HumanMessage(content=user_query)], "steps": []},
    # )

    # 3) 反馈失败，未超重试上限
    run_case(
        "feedback_fail_once",
        {
            "scratchpad": [HumanMessage(content=user_query)],
            "steps": [
                {"i": 1, "m": " ", "t": "Load data", "kind": "preprocess"},
                {"i": 2, "m": " ", "t": "Compute ARI", "kind": "evaluate"},
            ],
            "plan_status": "executing",
            "step_retry_counts": {0: 0},
            "last_feedback": {"step_idx": 0, "mark": "✗", "message": "File not found"},
        },
    )

    # 4) 反馈失败，超重试上限（假设 MAX_RETRY_PER_STEP=3）
    run_case(
        "feedback_fail_max",
        {
            "scratchpad": [],
            "steps": [
                {"i": 1, "m": "✗", "t": "Load data", "kind": "preprocess"},
                {"i": 2, "m": " ", "t": "Compute ARI", "kind": "evaluate"},
            ],
            "plan_status": "executing",
            "step_retry_counts": {0: 3},
            "last_feedback": {"step_idx": 0, "mark": "✗", "message": "Still missing input"},
        },
    )

    # 5) 反馈成功，推进到下一步
    run_case(
        "feedback_success",
        {
            "scratchpad": [],
            "steps": [
                {"i": 1, "m": " ", "t": "Load data", "kind": "preprocess"},
                {"i": 2, "m": " ", "t": "Compute ARI", "kind": "evaluate"},
            ],
            "plan_status": "executing",
            "step_retry_counts": {0: 0},
            "last_feedback": {"step_idx": 0, "mark": "✓", "message": "Data loaded"},
        },
    )

    # 6) 所有步骤已完成
    run_case(
        "all_done",
        {
            "scratchpad": [],
            "steps": [
                {"i": 1, "m": "✓", "t": "Load data", "kind": "preprocess"},
                {"i": 2, "m": "✓", "t": "Compute ARI", "kind": "evaluate"},
            ],
            "plan_status": "executing",
            "step_retry_counts": {},
        },
    )

    # 7) 无效反馈索引
    run_case(
        "bad_index",
        {
            "scratchpad": [],
            "steps": [
                {"i": 1, "m": " ", "t": "Load data", "kind": "preprocess"},
            ],
            "plan_status": "executing",
            "step_retry_counts": {},
            "last_feedback": {"step_idx": 5, "mark": "✓", "message": "Impossible index"},
        },
    )
