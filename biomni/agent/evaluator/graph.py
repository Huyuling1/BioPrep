import os, json, datetime
from typing_extensions import Dict, Any, List

from langgraph.graph import StateGraph
from langgraph.constants import START, END
from langchain_core.messages import AIMessage
from biomni.helpers.utils import safe_json_loads
from biomni.agent.evaluator.state import EvaluatorState
from biomni.agent.executor.state import StepFeedback
from biomni.agent.a1_evaluator import A1Evaluator
import re as _re

EVAL_TAG = "[Evaluator]"


def _extract_last_code_and_output(logs) -> tuple:
    """
    从执行日志中提取最后一次执行的代码和输出。
    日志格式通常包含 <execute>...</execute> 和 <observation>...</observation>
    """
    last_code = ""
    last_output = ""
    
    # 合并所有日志为一个字符串
    full_log = "\n".join(logs) if isinstance(logs, list) else str(logs)
    
    # 提取所有 execute 块中的代码
    execute_matches = _re.findall(r"<execute>(.*?)</execute>", full_log, _re.DOTALL)
    
    # 过滤掉模板/示例代码
    invalid_patterns = [
        "your_python_code_here",
        "your_final_answer",
    ]
    
    valid_codes = []
    for code in execute_matches:
        code_stripped = code.strip()
        is_template = False
        for pattern in invalid_patterns:
            if pattern in code_stripped:
                is_template = True
                break
        if not is_template and len(code_stripped) > 20:
            valid_codes.append(code_stripped)
    
    if valid_codes:
        last_code = valid_codes[-1]
    
    # 提取所有 observation 块中的输出
    obs_matches = _re.findall(r"<observation>(.*?)</observation>", full_log, _re.DOTALL)
    if obs_matches:
        last_output = obs_matches[-1].strip()
    
    # 如果输出太长，截断
    if len(last_output) > 5000:
        last_output = last_output[:2500] + "\n... [truncated] ...\n" + last_output[-2500:]
    if len(last_code) > 3000:
        last_code = last_code[:1500] + "\n... [truncated] ...\n" + last_code[-1500:]
    
    return last_code, last_output

def _prepare_instruction(user_task: str, all_steps: List[Dict[str, Any]], artifacts: List[Dict[str, Any]]) -> str:
    """Prepare instruction for evaluator - all steps executed in one call."""
    step_lines = "\n".join([f"{s['step_number']}. {s['description']}" for s in all_steps])
    art_lines = "\n".join([
        f"- {a.get('path', a)}" + (f"  [data_type: {a['data_type']}]" if isinstance(a, dict) and a.get('data_type') else "")
        for a in artifacts
    ]) if artifacts else "(none)"
    data_types = [a.get('data_type') for a in artifacts if isinstance(a, dict) and a.get('data_type')]
    data_type_hint = f"\n# Identified data type: {data_types[0]}" if data_types else ""
    return f"""
# High-level task (context only):
{user_task}
{data_type_hint}
# Evaluation steps to complete:
{step_lines}

# Preprocessed artifacts you can use:
{art_lines}

# WORKFLOW:
1. Execute code using <execute>...</execute> blocks to run evaluations
2. After ALL evaluation steps are done, provide the final result in a <solution>...</solution> block

# EXECUTION PHASE:
- Use <execute> blocks to run evaluation code (compute ARI, NMI, etc.)
- Load the preprocessed data from artifacts
- Print results so you can see the computed metrics

# FINAL OUTPUT (after all evaluation is complete):
When all evaluation is finished, return ONLY a <solution> block with this JSON format:

<solution>
{{
  "success": true/false,
  "message": "<short summary of evaluation results>",
  "metrics": {{"ari": <value>, "nmi": <value>, ...}},
  "evaluation_result": {{"<key>": <value>}},
  "artifacts": [
    {{"path": "<file_path>", "type": "<filetype>", "desc": "<description>"}}
  ]
}}
</solution>

# IMPORTANT RULES:
- Execute evaluation code FIRST, then provide solution with computed metrics
- Do NOT output <solution> until all evaluation code has run
- Do NOT add steps beyond what is listed
- If an error occurs, set success=false with error message
"""



def _call_core_eval(core_agent: A1Evaluator, instruction: str, artifacts: List, metrics: Dict):
    """Call the A1Evaluator and parse the response."""
    logs, final_content = core_agent.go(instruction)
    try:
        structured_res = safe_json_loads(final_content)
    except Exception as e:
        structured_res = {"success": False, "message": f"Parse error: {e}"}

    success = bool(structured_res.get("success", True))
    message = str(structured_res.get("message", "") or "")
    new_artifacts = structured_res.get("artifacts", artifacts)
    new_metrics = structured_res.get("metrics", metrics)
    
    # 提取最后执行的代码和输出
    last_code, last_output = _extract_last_code_and_output(logs)

    return success, message, new_artifacts, new_metrics, logs, last_code, last_output


def _run_all_evaluations(core_agent: A1Evaluator, state: EvaluatorState) -> Dict[str, Any]:
    """Run all evaluation steps in a single unified call (like executor)."""
    user_task = state.get("user_task", "")
    eval_steps = state.get("eval_steps", []) or []
    artifacts = state.get("artifacts", []) or []
    metrics = state.get("metrics") or {}

    scratchpad = []
    structured_steps = [
        {"step_index": idx, "step_number": s["i"], "description": s["t"]}
        for idx, s in enumerate(eval_steps)
    ]

    if not structured_steps:
        fb: StepFeedback = {"step_idx": -1, "mark": "✗", "message": "No evaluation steps to execute"}
        return {
            "metrics": metrics,
            "artifacts": artifacts,
            "evaluation_summary": fb["message"],
            "output_paths": [],
            "step_feedback": fb,
            "scratchpad": scratchpad,
            "last_raw_result": None,
            "skip_remaining": True,
            "last_code": "",
            "last_output": "",
        }

    # Prepare single instruction for all steps (unified execution)
    instruction = _prepare_instruction(
        user_task=user_task,
        all_steps=structured_steps,
        artifacts=artifacts,
    )

    scratchpad.append(AIMessage(
        content=f"{EVAL_TAG} Running evaluation pipeline with {len(eval_steps)} steps"
    ))
    
    # 获取 memory context（如果在 state 中提供）
    memory_context = state.get("memory_context", {})

    # Single call to execute all evaluation steps
    success, message, new_artifacts, new_metrics, raw_logs, last_code, last_output = _call_core_eval(
        core_agent,
        instruction,
        artifacts,
        metrics,
    )

    scratchpad.append(AIMessage(
        content=f"{EVAL_TAG} Pipeline result: {'SUCCESS' if success else 'FAILURE'}\n{message}"
    ))

    # Get all step indices for feedback
    all_step_indices = [s["step_index"] for s in structured_steps]

    # Generate feedback with completed_idxs
    if success:
        # All steps completed
        fb: StepFeedback = {
            "step_idx": structured_steps[-1]["step_index"] if structured_steps else -1,
            "mark": "✓",
            "message": message,
            "completed_idxs": all_step_indices,
        }
    else:
        # On failure: mark all steps except the last as completed
        completed_idxs = all_step_indices[:-1] if len(all_step_indices) > 1 else []
        fb: StepFeedback = {
            "step_idx": structured_steps[-1]["step_index"] if structured_steps else -1,
            "mark": "✗",
            "message": message,
            "completed_idxs": completed_idxs,
        }

    return {
        "metrics": new_metrics,
        "artifacts": new_artifacts,
        "evaluation_summary": message,
        "output_paths": [],
        "step_feedback": fb,
        "scratchpad": scratchpad,
        "last_raw_result": raw_logs,
        "skip_remaining": not success,
        "last_code": last_code,
        "last_output": last_output,
    }


def _entry(state: EvaluatorState):
    return {}


def build_evaluator_workflow(core_agent: A1Evaluator):
    g = StateGraph(EvaluatorState)

    g.add_node("entry", _entry)

    def run_all(s):
        return _run_all_evaluations(core_agent, s)

    g.add_node("run_all_evaluations", run_all)

    g.add_edge(START, "entry")
    g.add_edge("entry", "run_all_evaluations")
    g.add_edge("run_all_evaluations", END)

    return g.compile().with_config({"tags": ["biomni-evaluator-v5-multistep"]})

if __name__ == "__main__":
    from pprint import pprint
    evaluator_agent = A1Evaluator(
        path="biomni_data_test/",
        llm="Qwen/Qwen3-14B",
        api_key='sk-7xnqFAmdvDftp0AqOHnoiGhBWvCPEq0MnzgbSDtYz1inTgZR', #os.getenv("OPENAI_API_KEY"),
        base_url='http://35.220.164.252:3888/v1', # os.getenv("OPENAI_API_BASE"),
        temperature=0.0,
        source='Custom',
    )
    evaluator_app = build_evaluator_workflow(evaluator_agent)
    def run_case(name: str, app, payload: EvaluatorState):
        print(f"\n=== {name} ===")
        res = app.invoke(payload)
        pprint(res)
    
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base_path = "/home/bingxing2/ailab/raojiyong/datasets/SC_data"

    user_query = f"""
Plan and execute a complete preprocessing AND evaluation workflow for the spatial transcriptomics dataset
(human dorsolateral prefrontal cortex) for downstream clustering with MAXIMAL data retention.

Evaluation:
- Using the preprocessed file, run evaluation tool with the following JSON args:
{{
  "data_path": "{base_path}/DLPFC151676_process_20251222_1701.h5ad",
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
    eval_steps = [
        {"i": 1, "m": " ", "t": "Load the processed file and run clustering evaluation using the provided JSON arguments.", "kind": "preprocess"},
        {"i": 2, "m": " ", "t": "Calculate ARI and generate summary plots/artifacts.", "kind": "evaluate"},
    ]

    run_case(
        "all_success",
        evaluator_app,
        EvaluatorState(
            user_task=user_query,
            eval_steps=eval_steps,
            artifacts=[],
            metrics={},
        ),
    )

    # 2) 第二步失败：如需真实失败，可让 A1 返回 success=false；这里结构保持一致
    run_case(
        "fail_second",
        {
            "user_task": user_query + "\n# Hint: deliberately fail on second step",
            "eval_steps": [
                {"i": 1, "m": " ", "t": "Load the processed file and run clustering evaluation using the provided JSON arguments.", "kind": "preprocess"},
                {"i": 2, "m": "✗", "t": "Calculate ARI and generate summary plots/artifacts.", "kind": "evaluate"},
            ],
            "artifacts": [],
            "metrics": {},
        },
    )
