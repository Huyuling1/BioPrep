import traceback, json, os, re, datetime
from typing_extensions import TypedDict, List, Dict, Any

from langgraph.graph import StateGraph
from langgraph.constants import START, END
from langchain_core.messages import AIMessage
from biomni.helpers.utils import safe_json_loads
from biomni.agent.executor.state import ExecutorState, StepFeedback
from biomni.agent.a1_executor import A1Executor

EXECUTOR_TAG = "[Executor]"

def _prepare_instruction(
        user_task: str,
        all_steps: List[Dict[str, Any]],
        memory_context: str = "",
    ) -> str:
    step_lines = "\n".join([f"{s['step_number']}. {s['description']}" for s in all_steps])
    memory_section = f"{memory_context.strip()}\n\n" if memory_context and memory_context.strip() else ""
    return f"""{memory_section}# High-level task (context only):
{user_task}

# Execution steps to complete:
{step_lines}

# WORKFLOW:
1. Execute code using <execute>...</execute> blocks to complete each step
2. After ALL steps are done, provide the final result in a <solution>...</solution> block

# EXECUTION PHASE:
- Use <execute> blocks to run Python/R/Bash code
- Complete the steps one by one
- Print results so you can see what happened

# FINAL OUTPUT (after all execution is complete):
When all steps are finished, return ONLY a <solution> block with this JSON format:

<solution>
{{
  "success": true/false,
  "message": "<short summary of what was done>",
  "artifacts": [
    {{"path": "<file_path>", "type": "<h5ad/png/csv/etc>", "desc": "<description>"}}
  ],
  "metrics": {{"<metric_name>": <value>}}
}}
</solution>

# IMPORTANT RULES:
- Execute code FIRST, then provide solution
- Do NOT output <solution> until all code execution is complete
- Do NOT add steps beyond what is listed
- If an error occurs, set success=false with error message
"""

def _extract_last_code_and_output(logs: List[str]) -> tuple:
    """
    从执行日志中提取最后一次执行的代码和输出。
    日志格式通常包含 <execute>...</execute> 和 <observation>...</observation>
    """
    import re
    last_code = ""
    last_output = ""
    
    # 合并所有日志为一个字符串
    full_log = "\n".join(logs) if isinstance(logs, list) else str(logs)
    
    # 提取所有 execute 块中的代码
    execute_matches = re.findall(r"<execute>(.*?)</execute>", full_log, re.DOTALL)
    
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
    obs_matches = re.findall(r"<observation>(.*?)</observation>", full_log, re.DOTALL)
    if obs_matches:
        last_output = obs_matches[-1].strip()
    
    # 如果输出太长，截断
    if len(last_output) > 5000:
        last_output = last_output[:2500] + "\n... [truncated] ...\n" + last_output[-2500:]
    if len(last_code) > 3000:
        last_code = last_code[:1500] + "\n... [truncated] ...\n" + last_code[-1500:]
    
    return last_code, last_output


def _call_a1(core: A1Executor, instruction: str, artifacts, metrics):
    logs, final_content = core.go(instruction)  # go 返回 (log, last_message_content)
    try:
        structured_res = safe_json_loads(final_content)
    except Exception as e:
        structured_res = {"success": False, "message": f"Parse error: {e}"}
    
    # Handle None case: safe_json_loads can return None for empty/invalid content
    if structured_res is None:
        structured_res = {
            "success": False, 
            "message": f"Failed to parse executor output (content was empty or invalid JSON). Raw output: {str(final_content)[:500]}"
        }

    success = bool(structured_res.get("success", True))
    msg = str(structured_res.get("message", "") or "")

    new_artifacts = structured_res.get("artifacts", artifacts)
    new_metrics = structured_res.get("metrics", metrics)
    
    # 提取最后执行的代码和输出
    last_code, last_output = _extract_last_code_and_output(logs)

    return success, msg, new_artifacts, new_metrics, logs, last_code, last_output

def _run_all_steps(core_agent: A1Executor, state: ExecutorState) -> Dict[str, Any]:
    user_task = state.get("user_task", "")
    steps = state.get("steps", []) or []
    artifacts = state.get("artifacts", []) or []
    metrics = state.get("metrics") or {}

    scratchpad = []
    structured_steps = [
        {"step_index": idx, "step_number": s["i"], "description": s["t"]}
        for idx, s in enumerate(steps)
    ]

    if not structured_steps:
        fb = {"step_idx": -1, "mark": "✗", "message": "No steps to execute"}
        return {
            "artifacts": artifacts,
            "metrics": metrics,
            "execution_summary": fb["message"],
            "step_feedback": fb,
            "scratchpad": scratchpad,
            "skip_remaining": True,
            "last_code": "",
            "last_output": "",
        }

    last_message = ""
    last_success = True
    last_idx = len(structured_steps) - 1
    completed_idxs: List[int] = []

    # 获取 memory context（skill library context，由 orchestrator 注入）
    memory_context = state.get("memory_context", "") or ""

    instruction = _prepare_instruction(
        user_task=user_task,
        all_steps=structured_steps,
        memory_context=memory_context,
    )

    scratchpad.append(AIMessage(content=f"{EXECUTOR_TAG} Running preprocess pipeline with {len(steps)} steps"))
    
    success, message, new_artifacts, new_metrics, raw, last_code, last_output = _call_a1(
        core_agent,
        instruction,
        artifacts,
        metrics,
    )
    
    scratchpad.append(AIMessage(
        content=f"{EXECUTOR_TAG} Pipeline result: {'SUCCESS' if success else 'FAILURE'}\n{message}"
    ))
    
    last_message = message
    last_success = success

    # Get all step indices for feedback
    all_step_indices = [s["step_index"] for s in structured_steps]

    # 3) grading (feedback with completed_idxs)
    if not success:
        # On failure: mark all steps except the last as completed (they ran before failure)
        # The last step is the one that failed
        completed_idxs = all_step_indices[:-1] if len(all_step_indices) > 1 else []
        fb = {
            "step_idx": structured_steps[-1]["step_index"], 
            "mark": "✗",
            "message": message,
            "completed_idxs": completed_idxs,
        }
        return {
            "artifacts": new_artifacts,
            "metrics": new_metrics,
            "execution_summary": message,
            "skip_remaining": True,
            "scratchpad": scratchpad,
            "step_feedback": fb,
            "last_code": last_code,
            "last_output": last_output,
        }

    # pipeline success - ALL steps completed
    fb = {
        "step_idx": structured_steps[-1]["step_index"],
        "mark": "✓",
        "message": message,
        "completed_idxs": all_step_indices,  # All steps completed
    }

    return {
        "artifacts": new_artifacts,
        "metrics": new_metrics,
        "execution_summary": last_message,
        "step_feedback": fb,
        "scratchpad": scratchpad,
        "last_code": last_code,
        "last_output": last_output,
    }


    
def _entry(state: ExecutorState) -> Dict[str, Any]:
    out = {}
    if "artifacts" not in state:
        out["artifacts"] = []
    if "metrics" not in state:
        out["metrics"] = {}
    if "scratchpad" not in state:
        out["scratchpad"] = []
    return out


def build_executor_workflow(core_agent: A1Executor):
    g = StateGraph(ExecutorState)

    g.add_node("entry", _entry)
    g.add_node("run_all_steps", lambda st: _run_all_steps(core_agent, st))

    g.add_edge(START, "entry")
    g.add_edge("entry", "run_all_steps")
    g.add_edge("run_all_steps", END)

    return g.compile().with_config({"tags": ["biomni-executor-v5-multi-step"]})

if __name__ == "__main__":
    from pprint import pprint
    executor_agent = A1Executor(
        path="biomni_data_test/",
        llm="Qwen/Qwen3-14B",
        api_key='sk-7xnqFAmdvDftp0AqOHnoiGhBWvCPEq0MnzgbSDtYz1inTgZR', #os.getenv("OPENAI_API_KEY"),
        base_url='http://35.220.164.252:3888/v1', # os.getenv("OPENAI_API_BASE"),
        temperature=0.0,
        source='Custom',
    )
    executor_app = build_executor_workflow(executor_agent)
    def run_case(name: str, app, payload: ExecutorState):
        print(f"\n=== {name} ===")
        res = app.invoke(payload)
        pprint(res)

    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base_path = "/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data"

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
    steps = [
        {"i": 1, "m": " ", "t": "Load data", "kind": "preprocess"},
        {"i": 2, "m": " ", "t": "Save the processed data", "kind": "preprocess"},
        # {"i": 3, "m": " ", "t": "Compute ARI", "kind": "evaluate"},
    ]

    # 1) 全部成功
    run_case(
        "all_success",
        executor_app,
        {"user_task": user_query, "steps": steps, "artifacts": [], "metrics": {}},
    )

    # 2) 第二步失败
    run_case(
        "fail_second",
        executor_app,
        {
            "user_task": user_query, 
            "steps": [
                {"i": 1, "m": " ", "t": "Load data", "kind": "preprocess"},
                {"i": 2, "m": "✗", "t": "Save the processed data", "kind": "preprocess"},
            ], 
        "artifacts": [], "metrics": {}},
    )

    # 3) 空步骤
    run_case(
        "no_steps",
        executor_app,
        {"user_task": user_query, "steps": [], "artifacts": [], "metrics": {}},
    )

    # 4) current_step_idx 越界（应自动绑定到最后一步）
    run_case(
        "out_of_range_current_idx",
        executor_app,
        {"user_task": user_query, "steps": steps, "artifacts": [], "metrics": {}, "current_step_idx": 10},
    )
