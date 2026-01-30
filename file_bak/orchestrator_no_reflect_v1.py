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
from biomni.agent.a1_evaluator import A1Evaluator
from biomni.agent.planner.graph_v4 import build_planner_workflow
from biomni.agent.executor.graph_v4 import build_executor_workflow  # 你的多-step Executor
from biomni.agent.evaluator.graph import build_evaluator_workflow  # 需要你实现的 Evaluator graph

from biomni.agent.planner.state import PlannerState, PlanStep
from biomni.agent.executor.state import ExecutorState, StepFeedback
from biomni.agent.evaluator.state import EvaluatorState


# ---------------------------------------------------------------------
# helper: build core agents + graphs
# ---------------------------------------------------------------------

def _build_core_agents() -> Tuple[A1Executor, A1Evaluator]:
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

    evaluator = A1Evaluator(
        path="biomni_data_test/",
        llm="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=0.0,
    )

    return executor, evaluator


def _build_graphs(executor_agent: A1Executor, evaluator_agent: A1Evaluator):
    """
    Build planner, executor and evaluator LangGraphs.
    """
    planner_app = build_planner_workflow()
    executor_app = build_executor_workflow(executor_agent)
    evaluator_app = build_evaluator_workflow(evaluator_agent)
    return planner_app, executor_app, evaluator_app


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

def _print_plan_steps(steps: List[PlanStep]):
    print("=== PLAN STEPS ===")
    for s in steps:
        i, m, t = s["i"], s["m"], s["t"]
        kind = s.get("kind", "other")
        print(f"{i}. [{m}] ({kind}) {t.splitlines()[0]}")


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
    core_executor, core_evaluator = _build_core_agents()
    planner_app, executor_app, evaluator_app = _build_graphs(core_executor, core_evaluator)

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

    print("=== INITIAL PLAN (structured steps) ===")
    _print_plan_steps(steps)
    print(f"\nFirst next_step_idx: {next_step_idx + 1} hint: {next_step_hint}")

    # ---- 3. 初始化 Executor / Evaluator 共享状态 ----
    executor_scratchpad: List[Any] = []   # Executor 专用日志
    evaluator_scratchpad: List[Any] = []  # Evaluator 专用日志

    artifacts: List[Dict[str, Any]] = []  # 所有产物（路径 / 类型 / 摘要）
    metrics: Dict[str, Any] = {}          # 全流程累积指标

    last_executor_state: Optional[ExecutorState] = None
    last_evaluator_state: Optional[EvaluatorState] = None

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

            # 更新 Executor 侧 state
            executor_scratchpad = executor_state.get("scratchpad", executor_scratchpad)
            artifacts = executor_state.get("artifacts", artifacts)
            metrics = executor_state.get("metrics", metrics)

            step_feedback = executor_state.get("step_feedback")
            last_executor_state = executor_state

            print(f"[Executor] feedback: {step_feedback}")

        elif kind == "evaluate":
            print("[Orchestrator] Dispatching to Evaluator ...")
            eval_steps = [s for s in steps if s["kind"] == "evaluate"]
            # 这里我们把所有 steps 也传给 Evaluator，方便它参考整体 plan。
            evaluator_input: EvaluatorState = {
                "user_task": user_query,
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

            print(f"[Evaluator] feedback: {step_feedback}")

        else:
            # kind == "other"：这里选择直接标记为成功
            print("[Orchestrator] kind='other', mark as SUCCESS without external agent.")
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
            print("[Orchestrator] WARNING: step_feedback is None, force failure.")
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

    return planner_state, last_executor_state, last_evaluator_state, artifacts, metrics