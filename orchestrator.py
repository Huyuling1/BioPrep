from __future__ import annotations

import os
import datetime
import atexit
from typing import List, Dict, Any, Optional, Tuple

from jupyter_client import KernelManager

from langchain_core.messages import HumanMessage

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

# Configuration management
from biomni.config import default_config

# Memory system for cross-agent state persistence and knowledge accumulation
from biomni.memory import MemoryManager, get_memory

# Run logger for recording multi-agent outputs
from biomni.run_logger import RunLogger, init_run_logger, get_run_logger, finalize_run_logger


# ──────────────────────────────────────────────────────────────────────────────
# Shared Jupyter Kernel Management
# ──────────────────────────────────────────────────────────────────────────────
_kernel_manager: Optional[KernelManager] = None
_memory_manager: Optional[MemoryManager] = None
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


def _get_memory_context_for_agent(agent: str) -> str:
    """Get memory context for injection into agent prompts.
    
    Args:
        agent: One of "Planner", "Executor", "Evaluator", "Reflector"
    
    Returns:
        Formatted memory context string, or empty string if memory not initialized
    """
    if _memory_manager is None:
        return ""
    
    try:
        return _memory_manager.get_agent_context(agent)
    except Exception as e:
        print(f"[Orchestrator] Warning: Failed to get memory context: {e}")
        return ""


def run_once(user_query: str, workspace_path: str = ".", run_logger: Optional[RunLogger] = None,
             manage_kernel: bool = True, manage_memory: bool = True):
    """Execute a single run of the multi-agent pipeline.
    
    Args:
        user_query: The user's task description
        workspace_path: Base path for memory persistence (default: current directory)
        run_logger: Optional RunLogger instance for logging agent outputs
        manage_kernel: Whether to start/stop the shared kernel (False when called from run_with_reflection)
        manage_memory: Whether to initialize/finalize memory manager (False when called from run_with_reflection)
    """
    global _memory_manager
    
    # Initialize run logger if not provided
    if run_logger is None:
        run_logger = init_run_logger()
    
    # Log the start of the run
    run_logger.log_orchestrator("Run Started", {
        "user_query": user_query,
        "workspace_path": workspace_path
    })
    
    # Start shared Jupyter kernel for cross-agent state persistence (only if managing kernel)
    if manage_kernel:
        _start_shared_kernel()
    
    # Initialize the three-tier memory system (only if managing memory)
    # - Short-term: Blackboard (variables, traces) via Jupyter Kernel
    # - Long-term: Skill Library (reusable code) + Knowledge Graph (schemas, rules)
    if manage_memory:
        _memory_manager = MemoryManager.initialize(
            user_task=user_query,
            workspace_path=workspace_path,
            use_sqlite=True,
            restore_previous=True,  # Restore skills and knowledge from previous sessions
        )
    
    final_status = "failed"  # Default status, updated on success
    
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
        
        # Log initial plan
        run_logger.log_planner("Initial Plan", {
            "plan_text": plan_text,
            "steps": steps,
            "plan_status": plan_status,
            "next_step_idx": next_step_idx,
            "next_step_hint": next_step_hint
        })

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
                
                # Record execution to memory system
                if _memory_manager and step_feedback:
                    _memory_manager.record_execution(
                        agent="Executor",
                        code=executor_state.get("last_code", ""),
                        output=executor_state.get("last_output", ""),
                        success=(step_feedback.get("mark") == "✓"),
                        step_idx=next_step_idx,
                        step_description=first_line,
                    )
                
                print("[Executor] feedback:", step_feedback)
                
                # Log executor output
                run_logger.log_executor(f"Step {next_step_idx + 1} Completed", {
                    "step_idx": next_step_idx,
                    "step_description": first_line,
                    "kind": kind,
                    "feedback": step_feedback,
                    "last_code": executor_state.get("last_code", ""),
                    "last_output": executor_state.get("last_output", ""),
                    "artifacts": artifacts,
                    "metrics": metrics
                })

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
                
                # Record evaluation to memory system
                if _memory_manager and step_feedback:
                    _memory_manager.record_execution(
                        agent="Evaluator",
                        code=evaluator_state.get("last_code", ""),
                        output=evaluator_state.get("last_output", ""),
                        success=(step_feedback.get("mark") == "✓"),
                        step_idx=next_step_idx,
                        step_description=first_line,
                    )
                    # Send evaluation metrics to memory for Reflector
                    if metrics:
                        _memory_manager.send_evaluation(metrics)
                
                print("[Evaluator] feedback:", step_feedback)
                
                # Log evaluator output
                run_logger.log_evaluator(f"Step {next_step_idx + 1} Completed", {
                    "step_idx": next_step_idx,
                    "step_description": first_line,
                    "kind": kind,
                    "feedback": step_feedback,
                    "last_code": evaluator_state.get("last_code", ""),
                    "last_output": evaluator_state.get("last_output", ""),
                    "artifacts": artifacts,
                    "metrics": metrics
                })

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
                
                # Log executor output (fallback case)
                run_logger.log_executor(f"Step {next_step_idx + 1} Completed (fallback)", {
                    "step_idx": next_step_idx,
                    "step_description": first_line,
                    "kind": kind,
                    "feedback": step_feedback,
                    "artifacts": artifacts,
                    "metrics": metrics
                })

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
            
            # Log planner update
            run_logger.log_planner("Plan Updated", {
                "steps": steps,
                "plan_status": plan_status,
                "next_step_idx": next_step_idx,
                "next_step_hint": next_step_hint,
                "step_retry_counts": step_retry_counts
            })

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
        
        # Inject memory context into reflector if available
        if _memory_manager:
            reflector_input["memory_context"] = _memory_manager.get_agent_context("Reflector")
        
        reflector_state: ReflectorState = reflector_app.invoke(reflector_input)
        
        # Log reflector output
        run_logger.log_reflector("Reflection Completed", {
            "global_status": reflector_state.get("global_status"),
            "reflection_summary": reflector_state.get("reflection_summary"),
            "improvement_suggestions": reflector_state.get("improvement_suggestions"),
            "replan_decision": reflector_state.get("replan_decision")
        })
        
        # Update final status based on plan outcome
        final_status = "completed" if plan_status == "completed" else "failed"
        
        # Log final result
        run_logger.log_orchestrator("Run Completed", {
            "final_status": final_status,
            "plan_status": plan_status,
            "artifacts": artifacts,
            "metrics": metrics
        })

        return planner_state, last_executor_state, last_evaluator_state, reflector_state, artifacts, metrics
    
    finally:
        # Finalize memory session (consolidate and persist) - only if managing memory
        if manage_memory and _memory_manager:
            _memory_manager.finalize(status=final_status)
            _memory_manager = None
        
        # Shutdown the shared kernel when done - only if managing kernel
        if manage_kernel:
            _shutdown_shared_kernel()


def _detect_primary_metric(metrics: Dict[str, Any]) -> Tuple[str, float]:
    """Detect the primary performance metric from a metrics dict.
    
    Priority order:
    1. Explicit "primary_metric" key if present
    2. Common clustering metrics: ari, nmi, silhouette
    3. Common regression metrics: r2, mse, mae
    4. First numeric value found
    
    Returns:
        Tuple of (metric_name, metric_value)
    """
    if not metrics:
        return "unknown", 0.0
    
    # Check for explicit primary metric
    if "primary_metric" in metrics:
        primary_name = metrics["primary_metric"]
        if primary_name in metrics:
            return primary_name, float(metrics[primary_name])
    
    # Priority list of common metrics (higher = better)
    priority_metrics = [
        "ari", "nmi", "ami", "silhouette", "accuracy", "f1", "auc", "r2",
    ]
    
    for metric_name in priority_metrics:
        if metric_name in metrics and metrics[metric_name] is not None:
            try:
                return metric_name, float(metrics[metric_name])
            except (ValueError, TypeError):
                continue
    
    # Fallback: first numeric value
    for key, value in metrics.items():
        if key in ("primary_metric",):
            continue
        try:
            return key, float(value)
        except (ValueError, TypeError):
            continue
    
    return "unknown", 0.0


def run_with_reflection(user_query: str, max_rounds: int = 3, workspace_path: str = "."):
    """Execute the multi-agent pipeline with reflection and optional re-planning.
    
    Performance-aware reflection: Only applies reflector suggestions when they lead
    to actual performance improvements. Rolls back to original query when performance
    decreases.
    
    The Jupyter kernel is shared across all rounds for variable persistence.
    
    Args:
        user_query: The user's task description
        max_rounds: Maximum number of reflection/re-planning rounds (default: 3)
        workspace_path: Base path for memory persistence (default: current directory)
    """
    global _memory_manager
    
    # Initialize run logger for the entire session (all rounds)
    run_logger = init_run_logger()
    run_logger.log_orchestrator("Session Started", {
        "user_query": user_query,
        "max_rounds": max_rounds,
        "workspace_path": workspace_path
    })
    
    # ========================================================================
    # Start shared Jupyter kernel ONCE for the entire session (all rounds)
    # This enables variable persistence across rounds
    # ========================================================================
    _start_shared_kernel()
    
    # Initialize the three-tier memory system ONCE for the entire session
    _memory_manager = MemoryManager.initialize(
        user_task=user_query,
        workspace_path=workspace_path,
        use_sqlite=True,
        restore_previous=True,
    )
    
    round_id = 1
    original_query = user_query
    last_working_query = user_query  # Query that produced best result so far
    best_metric_value = -1.0  # Track best performance achieved
    best_metric_name: Optional[str] = None  # Which metric we're tracking
    applied_reflection_hint: Optional[str] = None
    
    # Track final state for cleanup
    final_status = "failed"

    try:
        while round_id <= max_rounds:
            print(f"\n========================")
            print(f"   RUN ROUND {round_id}")
            print(f"========================")
            
            run_logger.log_orchestrator(f"Round {round_id} Started", {
                "round_id": round_id,
                "user_query": user_query
            })

            (
                planner_state,
                executor_state,
                evaluator_state,
                reflector_state,
                artifacts,
                metrics,
            ) = run_once(
                user_query, 
                workspace_path=workspace_path, 
                run_logger=run_logger,
                manage_kernel=False,  # Kernel is managed by run_with_reflection
                manage_memory=False,  # Memory is managed by run_with_reflection
            )
            
            # ====================================================================
            # Performance Tracking: Record this round's metrics
            # ====================================================================
            # Dynamically detect the primary metric from what the evaluator produced
            current_metric_name, current_metric_value = _detect_primary_metric(metrics)
            
            # Record to memory manager if available (created in run_once but cleared at end)
            # We track it here in the outer loop for cross-round comparison
            if round_id == 1:
                # First round - establish baseline
                best_metric_value = current_metric_value
                best_metric_name = current_metric_name
                last_working_query = user_query
                print(f"[Orchestrator] Baseline performance established: {current_metric_name}={current_metric_value:.4f}")
            else:
                # Compare using the same metric as baseline (consistency)
                if best_metric_name and best_metric_name in metrics:
                    current_metric_value = float(metrics[best_metric_name])
                    current_metric_name = best_metric_name
                
                performance_delta = current_metric_value - best_metric_value
                if performance_delta > 0:
                    # Performance improved - save this as new best
                    print(f"[Orchestrator] ✓ Performance IMPROVED: {current_metric_name} {best_metric_value:.4f} → {current_metric_value:.4f} (Δ={performance_delta:+.4f})")
                    best_metric_value = current_metric_value
                    last_working_query = user_query
                    
                    # Log successful reflection pattern for learning
                    if applied_reflection_hint:
                        run_logger.log_orchestrator("Successful Reflection", {
                            "reflection_hint": applied_reflection_hint,
                            "performance_delta": performance_delta,
                            "metric_name": current_metric_name,
                            "new_value": current_metric_value
                        })
                else:
                    # Performance decreased or stayed same - DO NOT adopt this suggestion
                    print(f"[Orchestrator] ✗ Performance DECREASED: {current_metric_name} {best_metric_value:.4f} → {current_metric_value:.4f} (Δ={performance_delta:+.4f})")
                    print(f"[Orchestrator] Rolling back - will NOT apply this reflection's suggestions")
                    
                    run_logger.log_orchestrator("Reflection Rollback", {
                        "failed_hint": applied_reflection_hint,
                        "performance_delta": performance_delta,
                        "metric_name": current_metric_name,
                        "rolled_back_to": best_metric_value
                    })

            replan_dec = reflector_state.get("replan_decision", {})
            improvement_suggestions = reflector_state.get("improvement_suggestions", "")
            improvement_suggestions = "\n".join(improvement_suggestions) if isinstance(improvement_suggestions, list) else str(improvement_suggestions)
            need_replan = replan_dec.get("need_replan", False)
            replan_hint = replan_dec.get("replan_hint", None)

            print("\n[Reflector] need_replan:", need_replan)
            
            run_logger.log_orchestrator(f"Round {round_id} Completed", {
                "round_id": round_id,
                "need_replan": need_replan,
                "replan_hint": replan_hint,
                "metrics": metrics,
                "current_metric": {current_metric_name: current_metric_value},
                "best_metric": {best_metric_name: best_metric_value} if best_metric_name else None
            })

            if not need_replan:
                print("[Reflector] Pipeline finalized successfully.")
                final_status = "completed"  # Update status for cleanup
                run_logger.log_orchestrator("Session Completed Successfully", {
                    "total_rounds": round_id,
                    "final_metrics": metrics,
                    "final_artifacts": artifacts,
                    "best_metric": {best_metric_name: best_metric_value} if best_metric_name else None
                })
                return {
                    "planner": planner_state,
                    "executor": executor_state,
                    "evaluator": evaluator_state,
                    "reflector": reflector_state,
                    "artifacts": artifacts,
                    "metrics": metrics,
                    "rounds": round_id,
                    "best_metric_name": best_metric_name,
                    "best_metric_value": best_metric_value,
                }

            # ====================================================================
            # Performance-Aware Replanning
            # ====================================================================
            if round_id > 1 and current_metric_value < best_metric_value:
                # Performance decreased in this round - use last working query instead
                print("[Orchestrator] Using last known good query due to performance decrease")
                user_query = last_working_query
                applied_reflection_hint = None  # Clear - we're not applying new hint
            else:
                # Apply new reflection suggestions
                print("[Reflector] Applying replan_hint → next round")
                step_summary = _summarize_steps_for_prompt(planner_state.get("steps", []))
                reflector_block = "\n\n # The raw plan is:\n" + step_summary + "\n\n # Improvement Suggestion:\n" + improvement_suggestions
                user_query = original_query + "\n\n# Reflector Hint:\n" + reflector_block
                applied_reflection_hint = replan_hint  # Track what we're trying
            
            round_id += 1

        print("[Reflector] Max rounds reached. Returning final state.")
        final_status = "completed"  # Update status for cleanup (max rounds is still success)
        run_logger.log_orchestrator("Session Completed (Max Rounds)", {
            "total_rounds": max_rounds,
            "final_metrics": metrics,
            "final_artifacts": artifacts,
            "best_metric": {best_metric_name: best_metric_value} if best_metric_name else None
        })
        return {
            "planner": planner_state,
            "executor": executor_state,
            "evaluator": evaluator_state,
            "reflector": reflector_state,
            "artifacts": artifacts,
            "metrics": metrics,
            "best_metric_name": best_metric_name,
            "best_metric_value": best_metric_value,
        }
    finally:
        # ====================================================================
        # Cleanup: Finalize memory and shutdown kernel at session end
        # ====================================================================
        # Finalize memory session (consolidate and persist)
        if _memory_manager:
            _memory_manager.finalize(status=final_status)
            _memory_manager = None
        
        # Shutdown the shared kernel
        _shutdown_shared_kernel()
        
        # Always finalize the run logger
        finalize_run_logger()


def launch_research():
    # _start_shared_kernel()
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base_path = "/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data"

    user_query = f"""
Clean the spatial transcriptomics dataset (human dorsolateral prefrontal cortex) at [{base_path}/DLPFC151676.h5ad] for downstream clustering with MAXIMAL data retention.

Goal:
- Phase 1: Preprocessing the raw data, and save as {base_path}/DLPFC151676_process_{current_datetime}.h5ad
- Phase 2: Run evaluation on preprocessed data, keep the ARI > 0.4

Using tool for evaluation (if tool is unavailable, report the error and stop):
- Invoke the following JSON args:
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
#     base_path = "/mnt/shared-storage-user/ai4sdata2-share/zhaorunkai/st_data"
#     user_query = f"""
# You are a scientific data integration agent for spatial transcriptomics.

# Your task is to integrate all relevant files under '{base_path}/151676' into a single
# AnnData (.h5ad) dataset that can be directly used by STAGATE_pyG.

# Do NOT hard-code the required schema.
# Instead, infer the required structure, keys, and semantics by inspecting
# the reference dataset: "/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC151676_process_v5.h5ad"

# Output:
# - Save the result as `<base_path>/151676_merged/stagate_ready_{current_datetime}.h5ad`
#     """

    # Run with memory persistence in the project root
    workspace_path = os.path.dirname(os.path.abspath(__file__))
    run_with_reflection(user_query, workspace_path=workspace_path)


if __name__ == "__main__":
    launch_research()
