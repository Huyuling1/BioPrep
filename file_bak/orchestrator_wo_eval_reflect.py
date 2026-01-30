# biomni/orchestrator_v2.py

from __future__ import annotations

# ---------------------------------------------------------------------
# imports
# ---------------------------------------------------------------------

import os
import datetime
from typing import List, Dict, Any, Optional, Tuple

from langchain_core.messages import HumanMessage

from biomni.agent.a1_executor import A1Executor
from biomni.agent.planner.graph_v4 import build_planner_workflow
from biomni.agent.executor.graph_v4 import build_executor_workflow  # 你的多-step Executor

from biomni.agent.planner.state import PlannerState, PlanStep
from biomni.agent.executor.state import ExecutorState, StepFeedback


def _safe_get(obj: Optional[dict], key: str, default=None):
    """Safe dict getter that handles None and non-dict objects."""
    if not isinstance(obj, dict):
        return default
    return obj.get(key, default)


# ---------------------------------------------------------------------
# helper: build core agents + graphs
# ---------------------------------------------------------------------

def _build_core_agents() -> A1Executor:
    """
    Create the core A1Executor agent used by Executor/Evaluator to actually run code / tools.

    修改这个函数的参数以适配你本地的 A1Executor 配置（路径、llm 名称等）。
    """
    executor = A1Executor(
        path="biomni_data_test/",
        llm="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=0.0,
    )
    return executor


def _build_graphs(executor_agent: A1Executor):
    """
    Build planner, executor and evaluator LangGraphs.
    """
    planner_app = build_planner_workflow()
    executor_app = build_executor_workflow(executor_agent)
    return planner_app, executor_app


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

def _print_plan_steps(steps: List[PlanStep]):
    print("=== PLAN STEPS ===")
    if not steps:
        print("<no steps>")
        return
    for s in steps:
        if not isinstance(s, dict):
            print("<invalid step entry>")
            continue
        i, m, t = s["i"], s["m"], s["t"]
        kind = s.get("kind", "other")
        first_line = t.splitlines()[0] if isinstance(t, str) and t else str(t)
        print(f"{i}. [{m}] ({kind}) {first_line}")


def _dispatch_kind(step: PlanStep) -> str:
    """
    Normalize step kind.
    """
    if not isinstance(step, dict):
        return "other"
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
    core_executor = _build_core_agents()
    planner_app, executor_app = _build_graphs(core_executor)

    # ---- 2. 初始化 Planner: 只给 scratchpad + 用户 query ----
    planner_state: PlannerState = planner_app.invoke(
        {
            "scratchpad": [HumanMessage(content=user_query)],
        }
    )

    # safety: planner_state may be None
    if planner_state is None or not isinstance(planner_state, dict):
        print("[Orchestrator] WARNING: planner_app.go returned None or invalid state. Aborting.")
        return {}, None, [], {}

    # 从 Planner 中取出初始化后的信息
    steps: List[PlanStep] = _safe_get(planner_state, "steps", []) or []
    plan_status: str = _safe_get(planner_state, "plan_status", "executing") or "executing"
    next_step_idx: int = _safe_get(planner_state, "next_step_idx", 0) or 0
    next_step_hint: Optional[str] = _safe_get(planner_state, "next_step_hint", None)
    planner_scratchpad = _safe_get(planner_state, "scratchpad", []) or []
    step_retry_counts = _safe_get(planner_state, "step_retry_counts", {}) or []

    print("=== INITIAL PLAN (structured steps) ===")
    _print_plan_steps(steps)
    print(f"\nFirst next_step_idx: {next_step_idx + 1} hint: {next_step_hint}")

    # ---- 3. 初始化 Executor 共享状态 ----
    executor_scratchpad: List[Any] = []   # Executor 专用日志

    artifacts: List[Dict[str, Any]] = []  # 所有产物（路径 / 类型 / 摘要）
    metrics: Dict[str, Any] = {}          # 全流程累积指标

    last_executor_state: Optional[ExecutorState] = None

    # ---- 4. 循环：执行每个 step，直到 completed/failed ----
    while plan_status == "executing":
        # 防御：若 next_step_idx 越界或步骤已全部完成，Planner 会在下一轮给出 completed
        if not steps or next_step_idx < 0 or next_step_idx >= len(steps):
            print(f"\n[Orchestrator] Invalid next_step_idx={next_step_idx}, break.")
            break

        step: PlanStep = steps[next_step_idx]
        step_desc = step["t"]
        first_line = step_desc.splitlines()[0]
        kind = _dispatch_kind(step)

        print(f"\n=== Performing step #{next_step_idx + 1} ({kind}) ===")
        print(f"STEP: {first_line}")

        # -----------------------------------------------------------------
        # 4.1 根据 kind 分派给 Executor / Evaluator / 直接完成
        # -----------------------------------------------------------------
        step_feedback: Optional[StepFeedback] = None

        if kind == "preprocess":
            print("[Orchestrator] Dispatching to Executor ...")
            exe_steps = [s for s in steps if s["kind"] == "preprocess"]
            executor_input: ExecutorState = {
                "user_task": user_query,
                "steps": exe_steps,
                "current_step_idx": next_step_idx,
                "current_step_hint": next_step_hint,
                "scratchpad": executor_scratchpad,
                "artifacts": artifacts,
                "metrics": metrics,
                # 如果你的 ExecutorState 里还有 execution_history 等字段，这里按需补充
            }

            executor_state: ExecutorState = executor_app.invoke(executor_input)
            if not executor_state or not isinstance(executor_state, dict):
                print("[Orchestrator] WARNING: Executor returned invalid state. Treat as failure feedback.")
                executor_state = {}

            # 更新 Executor 侧 state (safe)
            executor_scratchpad = _safe_get(executor_state, "scratchpad", executor_scratchpad) or executor_scratchpad
            artifacts = _safe_get(executor_state, "artifacts", artifacts) or artifacts
            metrics = _safe_get(executor_state, "metrics", metrics) or metrics

            step_feedback = _safe_get(executor_state, "step_feedback", None)
            last_executor_state = executor_state

            print(f"[Executor] feedback: {step_feedback}")

        elif kind == "evaluate":
            # Evaluator removed: treat evaluate steps as no-op (marked success)
            print("[Orchestrator] kind='evaluate', but Evaluator removed; mark as SKIPPED/SUCCESS.")
            step_feedback = {
                "step_idx": next_step_idx,
                "mark": "✓",
                "message": "Evaluation step skipped because no evaluator is configured.",
            }

        else:
            # kind == "other"：这里选择直接标记为成功
            print("[Orchestrator] kind='other', mark as SUCCESS without external agent.")
            step_feedback = {
                "step_idx": next_step_idx,
                "mark": "✓",
                "message": "Step of kind 'other' marked as completed by orchestrator.",
            }

        if step_feedback is None:
            # 极端情况：agent 没有返回 feedback，视为失败，但继续把失败信息回给 Planner，让 Planner 决定下一步
            step_feedback = {
                "step_idx": next_step_idx,
                "mark": "✗",
                "message": "No step_feedback returned from agent.",
            }
            print("[Orchestrator] WARNING: step_feedback is None, record failure and continue.")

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
        if planner_state is None or not isinstance(planner_state, dict):
            print("[Orchestrator] WARNING: planner_app.invoke returned None or invalid planner state. Mark plan as failed.")
            plan_status = "failed"
            break

        # 更新 Planner 状态
        planner_scratchpad = _safe_get(planner_state, "scratchpad", planner_scratchpad) or planner_scratchpad
        steps = _safe_get(planner_state, "steps", steps) or steps
        step_retry_counts = _safe_get(planner_state, "step_retry_counts", step_retry_counts) or step_retry_counts
        plan_status = _safe_get(planner_state, "plan_status", plan_status) or plan_status
        next_step_idx = _safe_get(planner_state, "next_step_idx", next_step_idx) or next_step_idx
        next_step_hint = _safe_get(planner_state, "next_step_hint", next_step_hint)

        print(f"[Planner] plan_status: {plan_status}")
        print(f"[Planner] next_step_idx: {next_step_idx}   hint: {next_step_hint}")

        # 当 Planner 判定 completed/failed 时退出循环
        if plan_status in ("completed", "failed"):
            break

    # ---- 5. 最终打印 / 返回 ----
    print("\n=== FINAL PLAN STATUS ===")
    print(f"plan_status: {plan_status}")

    print("\n=== FINAL STEPS ===")
    _print_plan_steps(steps)

    print("\n=== FINAL METRICS ===")
    print(f"{metrics}")

    print("\n=== FINAL ARTIFACTS ===")
    for a in artifacts:
        print(a)

    return planner_state, last_executor_state, artifacts, metrics