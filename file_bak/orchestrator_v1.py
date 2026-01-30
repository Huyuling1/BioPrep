# biomni/orchestrator_v2.py

from __future__ import annotations

# ---------------------------------------------------------------------
# imports
# ---------------------------------------------------------------------

import os
import datetime
import builtins
from typing import List, Dict, Any, Optional

from langchain_core.messages import HumanMessage

from biomni.agent.a1_executor import A1Executor
from biomni.agent.planner.graph_v4 import build_planner_workflow
from biomni.agent.executor.graph_v4 import build_executor_workflow  # 你的多-step Executor
from biomni.agent.evaluator.graph import build_evaluator_workflow  # 需要你实现的 Evaluator graph

from biomni.agent.planner.state import PlannerState, PlanStep
from biomni.agent.executor.state import ExecutorState, StepFeedback
from biomni.agent.evaluator.state import EvaluatorState


# ---------------------------------------------------------------------
# helper: build core agents + graphs
# ---------------------------------------------------------------------

def _build_core_agent() -> A1Executor:
    """
    Create the core A1Executor1 agent used by Executor/Evaluator to actually run code / tools.

    修改这个函数的参数以适配你本地的 A1Executor 配置（路径、llm 名称等）。
    """
    return A1Executor(
        path="biomni_data_test/",
        llm="gpt-4.1",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=0.0,
    )


def _build_graphs(core_agent: A1Executor):
    """
    Build planner, executor and evaluator LangGraphs.
    """
    planner_app = build_planner_workflow()
    executor_app = build_executor_workflow(core_agent)
    evaluator_app = build_evaluator_workflow(core_agent)
    return planner_app, executor_app, evaluator_app


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

def _print_plan_steps(steps: List[PlanStep]):
    log("=== PLAN STEPS ===")
    for s in steps:
        i, m, t = s["i"], s["m"], s["t"]
        kind = s.get("kind", "other")
        log(f"{i}. [{m}] ({kind}) {t.splitlines()[0]}")


def _dispatch_kind(step: PlanStep) -> str:
    """
    Normalize step kind.
    """
    k = step.get("kind", "other")
    if k not in ("preprocess", "evaluate", "other"):
        return "other"
    return k


# ---------------------------------------------------------------------
# core orchestration loop
# ---------------------------------------------------------------------

def run_pipeline_for_query(user_query: str):
    """
    High-level orchestration:

    1) Call Planner once to generate full checklist plan + first next_step_idx.
    2) While plan_status == "executing":
         - Look at current step's `kind`:
             * "preprocess" → call Executor
             * "evaluate"   → call Evaluator
             * "other"      → mark success directly (Planner 视为已完成)
         - Pass returned step_feedback back into Planner.
         - Planner updates steps / retry counts / status and chooses next step.
    3) Stop when plan_status in {"completed", "failed"}.

    Returns:
        final_planner_state, final_executor_state, final_evaluator_state, artifacts, metrics
    """
    # ---- 1. 构建 core_agent + graphs ----
    core_agent = _build_core_agent()
    planner_app, executor_app, evaluator_app = _build_graphs(core_agent)

    # ---- 2. 初始化 Planner: 只给 scratchpad + 用户 query ----
    planner_state: PlannerState = planner_app.invoke(
        {
            "scratchpad": [HumanMessage(content=user_query)],
            # 其它字段 (steps, plan_status, ...) 在 graph 中自动填充
        }
    )

    # 从 Planner 中取出初始化后的信息
    steps: List[PlanStep] = planner_state.get("steps", []) or []
    plan_status: str = planner_state.get("plan_status", "executing")
    next_step_idx: int = planner_state.get("next_step_idx", 0)
    next_step_hint: Optional[str] = planner_state.get("next_step_hint")
    planner_scratchpad = planner_state.get("scratchpad", [])
    step_retry_counts = planner_state.get("step_retry_counts", {})

    log("=== INITIAL PLAN (structured steps) ===")
    _print_plan_steps(steps)
    log(f"\nFirst next_step_idx: {next_step_idx + 1} hint: {next_step_hint}")

    # ---- 3. 初始化 Executor / Evaluator 共享状态 ----
    executor_scratchpad: List[Any] = []   # Executor 专用日志
    evaluator_scratchpad: List[Any] = []  # Evaluator 专用日志

    artifacts: List[Dict[str, Any]] = []  # 所有产物（路径 / 类型 / 摘要）
    metrics: Dict[str, Any] = {}          # 全流程累积指标

    last_executor_state: Optional[ExecutorState] = None
    last_evaluator_state: Optional[EvaluatorState] = None

    # ---- 4. 循环：执行每个 step，直到 completed/failed ----
    round_idx = 0
    while plan_status == "executing":
        round_idx += 1

        # 防御：若 next_step_idx 越界或步骤已全部完成，Planner 会在下一轮给出 completed
        if not steps or next_step_idx < 0 or next_step_idx >= len(steps):
            log(f"\n[Orchestrator] Invalid next_step_idx={next_step_idx}, break.")
            break

        step: PlanStep = steps[next_step_idx]
        step_desc = step["t"]
        first_line = step_desc.splitlines()[0]
        kind = _dispatch_kind(step)

        log(f"\n=== ROUND {round_idx}: executing step #{next_step_idx + 1} ({kind}) ===")
        log(f"STEP: {first_line}")

        # -----------------------------------------------------------------
        # 4.1 根据 kind 分派给 Executor / Evaluator / 直接完成
        # -----------------------------------------------------------------
        step_feedback: Optional[StepFeedback] = None

        if kind == "preprocess":
            log("[Orchestrator] Dispatching to Executor ...")
            exe_steps = [s for s in steps if s["kind"] == "preprocess"]
            executor_input: ExecutorState = {
                "steps": exe_steps,
                "current_step_idx": next_step_idx,
                "current_step_hint": next_step_hint,
                "scratchpad": executor_scratchpad,
                "artifacts": artifacts,
                "metrics": metrics,
                # 如果你的 ExecutorState 里还有 execution_history 等字段，这里按需补充
            }

            executor_state: ExecutorState = executor_app.invoke(executor_input)

            # 更新 Executor 侧 state
            executor_scratchpad = executor_state.get("scratchpad", executor_scratchpad)
            artifacts = executor_state.get("artifacts", artifacts)
            metrics = executor_state.get("metrics", metrics)

            step_feedback = executor_state.get("step_feedback")
            last_executor_state = executor_state

            log(f"[Executor] feedback: {step_feedback}")

        elif kind == "evaluate":
            log("[Orchestrator] Dispatching to Evaluator ...")
            eval_steps = [s for s in steps if s["kind"] == "evaluate"]
            # 这里我们把所有 steps 也传给 Evaluator，方便它参考整体 plan。
            evaluator_input: EvaluatorState = {
                # "user_task": user_query,
                "eval_steps": eval_steps,        # 或者只传 kind=="evaluate" 的子集，由你在 Evaluator 内部筛
                "plan_text": None,               # 如果你在 PlannerState 里保存了 plan_text，这里可以带上
                "scratchpad": evaluator_scratchpad,
                "artifacts": artifacts,
                "metrics": metrics,
                "eval_config": {
                    # 可选：例如阈值设定
                    # "ari_min": 0.6,
                },
            }

            evaluator_state: EvaluatorState = evaluator_app.invoke(evaluator_input)

            evaluator_scratchpad = evaluator_state.get("scratchpad", evaluator_scratchpad)
            artifacts = evaluator_state.get("artifacts", artifacts)
            metrics = evaluator_state.get("metrics", metrics)

            step_feedback = evaluator_state.get("step_feedback")
            last_evaluator_state = evaluator_state

            log(f"[Evaluator] feedback: {step_feedback}")

        else:
            # kind == "other"：这里选择直接标记为成功
            log("[Orchestrator] kind='other', mark as SUCCESS without external agent.")
            step_feedback = {
                "step_idx": next_step_idx,
                "mark": "✓",
                "message": "Step of kind 'other' marked as completed by orchestrator.",
            }

        if step_feedback is None:
            # 极端情况：agent 没有返回 feedback，视为失败
            step_feedback = {
                "step_idx": next_step_idx,
                "mark": "✗",
                "message": "No step_feedback returned from agent.",
            }
            log("[Orchestrator] WARNING: step_feedback is None, force failure.")
            break

        # -----------------------------------------------------------------
        # 4.2 把 feedback 回写给 Planner，更新 step 标记 + 重新选择下一步
        # -----------------------------------------------------------------
        planner_input: PlannerState = {
            "scratchpad": planner_scratchpad,
            "steps": steps,
            "plan_status": plan_status,
            "step_retry_counts": step_retry_counts,
            # 上一轮 agent 给的反馈：{step_idx, mark, message}
            "last_feedback": step_feedback,
        }

        planner_state = planner_app.invoke(planner_input)

        # 更新 Planner 状态
        planner_scratchpad = planner_state.get("scratchpad", planner_scratchpad)
        steps = planner_state.get("steps", steps)
        step_retry_counts = planner_state.get("step_retry_counts", step_retry_counts)
        plan_status = planner_state.get("plan_status", plan_status)
        next_step_idx = planner_state.get("next_step_idx", next_step_idx)
        next_step_hint = planner_state.get("next_step_hint", next_step_hint)

        log(f"[Planner] plan_status: {plan_status}")
        log(f"[Planner] next_step_idx: {next_step_idx}   hint: {next_step_hint}")

        # 当 Planner 判定 completed/failed 时退出循环
        if plan_status in ("completed", "failed"):
            break

    # ---- 5. 最终打印 / 返回 ----
    log("\n=== FINAL PLAN STATUS ===")
    log(f"plan_status: {plan_status}")

    log("\n=== FINAL STEPS ===")
    _print_plan_steps(steps)

    log("\n=== FINAL METRICS ===")
    log(f"{metrics}")

    log("\n=== FINAL ARTIFACTS ===")
    for a in artifacts:
        log(a)

    return planner_state, last_executor_state, last_evaluator_state, artifacts, metrics


# ---------------------------------------------------------------------
# example: ST preprocessing + evaluation task
# ---------------------------------------------------------------------
def log(x: str):
    msg = str(x)
    print(msg)
    run_logs.append(msg)     
      
def main():
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base_path = "/home/bingxing2/ailab/raojiyong/datasets/SC_data"
    user_query = f"""
Plan and execute a complete preprocessing AND evaluation workflow for the spatial transcriptomics dataset
(human dorsolateral prefrontal cortex) for downstream clustering with MAXIMAL data retention.

Phase 1 (preprocess): 
- Preprocess the raw data at [{base_path}/DLPFC151676.h5ad], and save as DLPFC151676_process_{current_datetime}.h5ad

Phase 2 (evaluation):
- Using the preprocessed file, run evaluation with the following JSON args:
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

Output Sections (order):
1. Confirmation lines
2. Processed file path
3. Evaluation summary + ARI value + any artifact/plots
"""

    run_pipeline_for_query(user_query)


if __name__ == "__main__":
    run_logs = []
    main()
    log_text = "\n".join(run_logs)

    # Decode escape sequences
    if "\\n" in log_text or "\\t" in log_text:
        log_text = log_text.replace("\\n", "\n").replace("\\t", "\t")

    log_text = log_text.rstrip() + "\n"

    out_dir = "logs"
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"run_log_{ts}.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(log_text)

    print(f"Log written to {out_path}")