from __future__ import annotations

import os
import datetime
import atexit
from typing import List, Dict, Any, Optional, Tuple

from jupyter_client import KernelManager

from langchain_core.messages import HumanMessage

from biomni.config import default_config
from biomni.agent.a1_executor import A1Executor
from biomni.agent.a1_evaluator import A1Evaluator
from biomni.agent.planner.graph_v4 import build_planner_workflow
from biomni.agent.executor.graph_v4 import build_executor_workflow
from biomni.agent.evaluator.graph import build_evaluator_workflow
from biomni.agent.reflector.graph import build_reflector_workflow

from biomni.agent.planner.state import PlannerState, PlanStep
from biomni.agent.executor.state import ExecutorState, StepFeedback
from biomni.agent.evaluator.state import EvaluatorState
from biomni.agent.reflector.state import ReflectorState


# ──────────────────────────────────────────────────────────────────────────────
# Shared Jupyter Kernel Management
# ──────────────────────────────────────────────────────────────────────────────
_kernel_manager: Optional[KernelManager] = None
os.environ["BIOMNI_LOG_NOTEBOOK"] = "1"

def _start_shared_kernel() -> Optional[KernelManager]:
    """Start a shared Jupyter kernel for cross-agent state persistence.
    
    Both Executor and Evaluator will connect to this kernel via BIOMNI_KERNEL_FILE
    environment variable, enabling variable sharing between agents.
    """
    global _kernel_manager
    try:
        km = KernelManager(kernel_name="python3")
        km.start_kernel()
        connection_file = km.connection_file
        os.environ["BIOMNI_KERNEL_FILE"] = connection_file
        _kernel_manager = km
        print(f"[Orchestrator] Started shared Jupyter kernel: {connection_file}")
        
        # Register cleanup on exit
        atexit.register(_shutdown_shared_kernel)
        return km
    except Exception as e:
        print(f"[Orchestrator] Warning: Failed to start shared kernel: {e}")
        print("[Orchestrator] Falling back to local exec() for code execution")
        return None


def _shutdown_shared_kernel():
    """Shutdown the shared Jupyter kernel if running."""
    global _kernel_manager
    if _kernel_manager is not None:
        try:
            # Clear the env var first
            os.environ.pop("BIOMNI_KERNEL_FILE", None)
            _kernel_manager.shutdown_kernel(now=True)
            print("[Orchestrator] Shut down shared Jupyter kernel")
        except Exception as e:
            print(f"[Orchestrator] Warning: Error shutting down kernel: {e}")
        finally:
            _kernel_manager = None


def _build_core_agents() -> Tuple[A1Executor, A1Evaluator]:
    """Build core executor and evaluator agents using config settings.
    
    LLM settings are loaded from environment variables via config:
    - BIOMNI_EXECUTOR_* for executor-specific settings
    - BIOMNI_EVALUATOR_* for evaluator-specific settings
    - Falls back to BIOMNI_* global settings if agent-specific not set
    """
    # Get agent-specific configs from environment
    planner_cfg = default_config.get_agent_llm_config("planner")
    executor_cfg = default_config.get_agent_llm_config("executor")
    evaluator_cfg = default_config.get_agent_llm_config("evaluator")
    reflector_cfg = default_config.get_agent_llm_config("reflector")
    
    print(f"[Orchestrator] Planner LLM: {planner_cfg.model} (source={planner_cfg.source})")
    print(f"[Orchestrator] Executor LLM: {executor_cfg.model} (source={executor_cfg.source})")
    print(f"[Orchestrator] Evaluator LLM: {evaluator_cfg.model} (source={evaluator_cfg.source})")
    print(f"[Orchestrator] Reflector LLM: {reflector_cfg.model} (source={reflector_cfg.source})")
    
    executor = A1Executor(
        path=default_config.path,
        llm=executor_cfg.model,
        base_url=executor_cfg.base_url,
        api_key=executor_cfg.api_key,
        temperature=executor_cfg.temperature,
        source=executor_cfg.source,
        http_client=executor_cfg.http_verify,
    )

    evaluator = A1Evaluator(
        path=default_config.path,
        llm=evaluator_cfg.model,
        base_url=evaluator_cfg.base_url,
        api_key=evaluator_cfg.api_key,
        temperature=evaluator_cfg.temperature,
        source=evaluator_cfg.source,
        http_client=evaluator_cfg.http_verify,
    )

    return executor, evaluator


def _build_graphs(executor_agent: A1Executor, evaluator_agent: A1Evaluator):
    planner_app = build_planner_workflow()
    executor_app = build_executor_workflow(executor_agent)
    evaluator_app = build_evaluator_workflow(evaluator_agent)
    reflector_app = build_reflector_workflow()
    return planner_app, executor_app, evaluator_app, reflector_app


def _print_plan_steps(steps: List[PlanStep]):
    print("=== PLAN STEPS ===")
    for s in steps:
        i, m, t = s["i"], s["m"], s["t"]
        kind = s.get("kind", "other")
        print(f"{i}. [{m}] ({kind}) {t.splitlines()[0]}")


def _dispatch_kind(step: PlanStep) -> str:
    k = step.get("kind", "other")
    if k not in ("preprocess", "evaluate", "other"):
        return "other"
    return k


def _collect_contiguous_steps(
    steps: List[PlanStep], start_idx: int, target_kind: str
) -> Tuple[List[PlanStep], Dict[int, int]]:
    """Collect contiguous steps of the same kind starting from start_idx."""
    filtered: List[PlanStep] = []
    local_to_global: Dict[int, int] = {}

    for global_idx in range(start_idx, len(steps)):
        if _dispatch_kind(steps[global_idx]) != target_kind:
            break
        local_idx = len(filtered)
        local_to_global[local_idx] = global_idx
        filtered.append(steps[global_idx])

    return filtered, local_to_global


def _remap_feedback_indices(
    step_feedback: Optional[StepFeedback], local_to_global: Dict[int, int]
) -> Optional[StepFeedback]:
    """Map executor/evaluator-local indices back to global step indices."""
    if not step_feedback:
        return step_feedback

    if "step_idx" in step_feedback:
        step_feedback["step_idx"] = local_to_global.get(
            step_feedback["step_idx"], step_feedback["step_idx"]
        )

    if "completed_idxs" in step_feedback:
        step_feedback["completed_idxs"] = [
            local_to_global.get(i, i) for i in step_feedback["completed_idxs"]
        ]

    return step_feedback


def _summarize_steps_for_prompt(steps: List[PlanStep]) -> str:
    lines = []
    for s in steps:
        i = s.get("i", "?")
        kind = s.get("kind", "other")
        first_line = str(s.get("t", "")).splitlines()[0]
        lines.append(f"{i}. ({kind}) {first_line}")
    return "\n".join(lines)

def run_once(user_query: str):
    # Start shared Jupyter kernel for cross-agent state persistence
    km = _start_shared_kernel()
    
    try:
        core_executor, core_evaluator = _build_core_agents()
        planner_app, executor_app, evaluator_app, reflector_app = _build_graphs(core_executor, core_evaluator)

        planner_state: PlannerState = planner_app.invoke({
            "scratchpad": [HumanMessage(content=user_query)],
        })

        steps: List[PlanStep] = planner_state.get("steps", []) or []
        plan_status: str = planner_state.get("plan_status", "executing")
        next_step_idx: int = planner_state.get("next_step_idx", 0)
        next_step_hint: Optional[str] = planner_state.get("next_step_hint")
        planner_scratchpad = planner_state.get("scratchpad", [])
        step_retry_counts = planner_state.get("step_retry_counts", {})
        plan_text = planner_state.get("plan_text")

        print("=== INITIAL PLAN (structured steps) ===")
        _print_plan_steps(steps)
        print("\nFirst next_step_idx:", (next_step_idx + 1), "hint:", next_step_hint)

        executor_scratchpad: List[Any] = []
        evaluator_scratchpad: List[Any] = []

        artifacts: List[Dict[str, Any]] = []
        metrics: Dict[str, Any] = {}
        last_executor_state: Optional[ExecutorState] = None
        last_evaluator_state: Optional[EvaluatorState] = None

        while plan_status == "executing":
            if not steps or next_step_idx < 0 or next_step_idx >= len(steps):
                print(f"\n[Orchestrator] Invalid next_step_idx={next_step_idx}, break.")
                break

            step: PlanStep = steps[next_step_idx]
            step_desc = step["t"]
            first_line = step_desc.splitlines()[0]
            kind = _dispatch_kind(step)

            print(f"\n=== Executing step #{next_step_idx + 1} ({kind}) ===")
            print("STEP:", first_line)

            step_feedback: Optional[StepFeedback] = None

            if kind in ("preprocess", "other"):
                print(f"[Orchestrator] Dispatching to Executor (kind='{kind}') ...")
                exe_steps, exe_to_global_idx = _collect_contiguous_steps(
                    steps, next_step_idx, kind
                )

                executor_input: ExecutorState = {
                    "user_task": user_query,
                    "plan_text": plan_text,
                    "steps": exe_steps,
                    "current_step_idx": next_step_idx,
                    "current_step_hint": next_step_hint,
                    "scratchpad": executor_scratchpad,
                    "artifacts": artifacts,
                    "metrics": metrics,
                }

                executor_state: ExecutorState = executor_app.invoke(executor_input)
                executor_scratchpad = executor_state.get("scratchpad", executor_scratchpad)
                artifacts = executor_state.get("artifacts", artifacts)
                metrics = executor_state.get("metrics", metrics)

                step_feedback = executor_state.get("step_feedback")
                last_executor_state = executor_state

                step_feedback = _remap_feedback_indices(step_feedback, exe_to_global_idx)
                # _print_plan_steps(steps)
                print("[Executor] feedback:", step_feedback)

            elif kind == "evaluate":
                print("[Orchestrator] Dispatching to Evaluator ...")
                # Build contiguous eval step list with global index mapping
                eval_steps, eval_to_global_idx = _collect_contiguous_steps(
                    steps, next_step_idx, "evaluate"
                )

                evaluator_input: EvaluatorState = {
                    "user_task": user_query,
                    "eval_steps": eval_steps,
                    "plan_text": plan_text,
                    "scratchpad": evaluator_scratchpad,
                    "artifacts": artifacts,
                    "metrics": metrics,
                    "eval_config": {},
                }

                evaluator_state: EvaluatorState = evaluator_app.invoke(evaluator_input)

                evaluator_scratchpad = evaluator_state.get("scratchpad", evaluator_scratchpad)
                artifacts = evaluator_state.get("artifacts", artifacts)
                metrics = evaluator_state.get("metrics", metrics)

                step_feedback = evaluator_state.get("step_feedback")
                last_evaluator_state = evaluator_state

                step_feedback = _remap_feedback_indices(step_feedback, eval_to_global_idx)
                # _print_plan_steps(steps)
                print("[Evaluator] feedback:", step_feedback)

            else:
                print("[Orchestrator] kind unrecognized, dispatching to Executor as fallback.")
                exe_steps, exe_to_global_idx = _collect_contiguous_steps(
                    steps, next_step_idx, kind
                )

                executor_input: ExecutorState = {
                    "user_task": user_query,
                    "plan_text": plan_text,
                    "steps": exe_steps,
                    "current_step_idx": 0,
                    "current_step_hint": next_step_hint,
                    "scratchpad": executor_scratchpad,
                    "artifacts": artifacts,
                    "metrics": metrics,
                }

                executor_state: ExecutorState = executor_app.invoke(executor_input)
                executor_scratchpad = executor_state.get("scratchpad", executor_scratchpad)
                artifacts = executor_state.get("artifacts", artifacts)
                metrics = executor_state.get("metrics", metrics)

                step_feedback = executor_state.get("step_feedback")
                last_executor_state = executor_state

                step_feedback = _remap_feedback_indices(step_feedback, exe_to_global_idx)
                print("[Executor] feedback:", step_feedback)

            if step_feedback is None:
                step_feedback = {
                    "step_idx": next_step_idx,
                    "mark": "✗",
                    "message": "No step_feedback returned from agent.",
                }
                print("[Orchestrator] WARNING: step_feedback is None, force failure.")
                break

            planner_input: PlannerState = {
                "scratchpad": planner_scratchpad,
                "steps": steps,
                "plan_status": plan_status,
                "step_retry_counts": step_retry_counts,
                "last_feedback": step_feedback,
            }

            planner_state = planner_app.invoke(planner_input)

            planner_scratchpad = planner_state.get("scratchpad", planner_scratchpad)
            steps = planner_state.get("steps", steps)
            step_retry_counts = planner_state.get("step_retry_counts", step_retry_counts)
            plan_status = planner_state.get("plan_status", plan_status)
            next_step_idx = planner_state.get("next_step_idx", next_step_idx)
            next_step_hint = planner_state.get("next_step_hint", next_step_hint)

            _print_plan_steps(steps)
            print("[Planner] plan_status:", plan_status)
            print("[Planner] next_step_idx:", next_step_idx, "hint:", next_step_hint)

            if plan_status in ("completed", "failed"):
                break

        print("\n=== FINAL STEPS ===")
        _print_plan_steps(steps)

        print("\n=== FINAL METRICS ===")
        print(f"{metrics}")

        reflector_input: ReflectorState = {
            "user_task": user_query,
            "steps": steps,
            "artifacts": artifacts,
            "metrics": metrics,
            "execution_result": (last_executor_state or {}).get("execution_summary", ""),
            "evaluation_result": (last_evaluator_state or {}).get("evaluation_summary", ""),
            "plan_status": plan_status,
            "planner_scratchpad": planner_scratchpad,
        }
        reflector_state: ReflectorState = reflector_app.invoke(reflector_input)

        return planner_state, last_executor_state, last_evaluator_state, reflector_state, artifacts, metrics
    
    finally:
        # Always shutdown the shared kernel when done
        _shutdown_shared_kernel()


def run_with_reflection(user_query: str, max_rounds: int = 1):
    round_id = 1
    original_query = user_query

    while round_id <= max_rounds:
        print(f"\n========================")
        print(f"   RUN ROUND {round_id}")
        print(f"========================")

        (
            planner_state,
            executor_state,
            evaluator_state,
            reflector_state,
            artifacts,
            metrics,
        ) = run_once(user_query)

        replan_dec = reflector_state.get("replan_decision", {})
        improvement_suggestions = reflector_state.get("improvement_suggestions", "")
        improvement_suggestions = "\n".join(improvement_suggestions) if isinstance(improvement_suggestions, list) else str(improvement_suggestions)
        need_replan = replan_dec.get("need_replan", False)
        replan_hint = replan_dec.get("replan_hint", None)

        print("\n[Reflector] need_replan:", need_replan)

        if not need_replan:
            print("[Reflector] Pipeline finalized successfully.")
            return {
                "planner": planner_state,
                "executor": executor_state,
                "evaluator": evaluator_state,
                "reflector": reflector_state,
                "artifacts": artifacts,
                "metrics": metrics,
                "rounds": round_id,
            }

        print("[Reflector] Applying replan_hint → next round")
        step_summary = _summarize_steps_for_prompt(planner_state.get("steps", []))
        reflector_block = "\n\n # The raw plan is:\n" + step_summary + "\n\n # Improvement Suggestion:\n" + improvement_suggestions
        user_query = original_query + "\n\n# Reflector Hint:\n" + reflector_block
        round_id += 1

    print("[Reflector] Max rounds reached. Returning final state.")
    return {
        "planner": planner_state,
        "executor": executor_state,
        "evaluator": evaluator_state,
        "reflector": reflector_state,
        "artifacts": artifacts,
        "metrics": metrics,
    }


def launch_research():
    base_path = "/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC"
    merged_path = "/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC_merged_v2"
    
    # 12 个子文件夹
    folder_list = [
        "151507", "151508", "151509", "151510",
        "151669", "151670", "151671", "151672",
        "151673", "151674", "151675", "151676"
    ]
    
    # 记录成功和失败的文件夹
    succeeded = []
    failed = []
    
    for idx, folder_name in enumerate(folder_list, 1):
        # 每个文件夹单独生成时间戳
        current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        
        print(f"\n{'='*60}")
        print(f"[{idx}/{len(folder_list)}] Processing folder: {folder_name}")
        print(f"Timestamp: {current_datetime}")
        print(f"{'='*60}")
        
        user_query = f"""
You are a scientific data integration agent for spatial transcriptomics.

Your task is to integrate all relevant files under '{base_path}/{folder_name}' into a single
AnnData (.h5ad) dataset that can be directly used by STAGATE_pyG.

Do NOT hard-code the required schema.
Instead, infer the required structure, keys, and semantics by inspecting
the reference dataset: "/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC151676_process_v5.h5ad"

Output:
- Save the result as `{merged_path}/DLPFC_{folder_name}_{current_datetime}.h5ad`
        """
        
        try:
            run_with_reflection(user_query)
            succeeded.append(folder_name)
            print(f"[{idx}/{len(folder_list)}] ✓ Completed: {folder_name}")
        except Exception as e:
            failed.append({"folder": folder_name, "error": str(e)})
            print(f"[{idx}/{len(folder_list)}] ✗ Failed: {folder_name}")
            print(f"    Error: {e}")
            continue  # 继续处理下一个文件夹
    
    # 最终汇总报告
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Total: {len(folder_list)}")
    print(f"Succeeded: {len(succeeded)} - {succeeded}")
    print(f"Failed: {len(failed)}")
    if failed:
        print("\nFailed details:")
        for item in failed:
            print(f"  - {item['folder']}: {item['error']}")
        
        # 保存失败记录到文件
        fail_log_path = f"{merged_path}/failed_folders_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(fail_log_path, "w") as f:
            f.write("Failed folders:\n")
            for item in failed:
                f.write(f"{item['folder']}: {item['error']}\n")
        print(f"\nFailed log saved to: {fail_log_path}")
    
    return {"succeeded": succeeded, "failed": failed}


if __name__ == "__main__":
    launch_research()
