from __future__ import annotations

import os
import re
import sys
import datetime
import atexit
import time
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
# Logging Utility
# ──────────────────────────────────────────────────────────────────────────────
class DualLogger:
    """Writes to both stdout/stderr and a log file simultaneously."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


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


def _get_memory_context_for_agent(agent: str, query: str = None) -> str:
    """Get memory context for injection into agent prompts.

    Args:
        agent: One of "Planner", "Executor", "Evaluator", "Reflector"
        query: Optional retrieval query override (e.g. step descriptions for Executor)

    Returns:
        Formatted memory context string, or empty string if memory not initialized
    """
    if _memory_manager is None:
        return ""

    try:
        return _memory_manager.get_agent_context(agent, query=query)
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
    _t_start = time.time()
    _pipeline_metrics = {"react_steps": 0, "actions": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    def _accumulate_agent_metrics(agent):
        m = getattr(agent, "metrics", None)
        if m:
            _pipeline_metrics["react_steps"] += m.get("react_steps", 0)
            _pipeline_metrics["actions"] += m.get("actions", 0)
            _pipeline_metrics["input_tokens"] += m.get("input_tokens", 0)
            _pipeline_metrics["output_tokens"] += m.get("output_tokens", 0)
            _pipeline_metrics["total_tokens"] += m.get("total_tokens", 0)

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

                exe_step_query = " ".join(s["t"] for s in exe_steps if s.get("t"))
                executor_input: ExecutorState = {
                    "user_task": user_query,
                    "plan_text": plan_text,
                    "steps": exe_steps,
                    "current_step_idx": next_step_idx,
                    "current_step_hint": next_step_hint,
                    "scratchpad": executor_scratchpad,
                    "artifacts": artifacts,
                    "metrics": metrics,
                    "memory_context": _get_memory_context_for_agent("Executor", query=exe_step_query),
                }

                executor_state: ExecutorState = executor_app.invoke(executor_input)
                executor_scratchpad = executor_state.get("scratchpad", executor_scratchpad)
                artifacts = executor_state.get("artifacts", artifacts)
                metrics = executor_state.get("metrics", metrics)

                step_feedback = executor_state.get("step_feedback")
                last_executor_state = executor_state
                _accumulate_agent_metrics(core_executor)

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
                _accumulate_agent_metrics(core_evaluator)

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
                    # Update skill reliability_score vs run best after each evaluate
                    if metrics:
                        metric_name, metric_value = _detect_primary_metric(metrics)
                        if metric_name != "unknown":
                            _memory_manager.update_run_performance(metric_value, metric_name)
                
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

                exe_step_query = " ".join(s["t"] for s in exe_steps if s.get("t"))
                executor_input: ExecutorState = {
                    "user_task": user_query,
                    "plan_text": plan_text,
                    "steps": exe_steps,
                    "current_step_idx": 0,
                    "current_step_hint": next_step_hint,
                    "scratchpad": executor_scratchpad,
                    "artifacts": artifacts,
                    "metrics": metrics,
                    "memory_context": _get_memory_context_for_agent("Executor", query=exe_step_query),
                }

                executor_state: ExecutorState = executor_app.invoke(executor_input)
                executor_scratchpad = executor_state.get("scratchpad", executor_scratchpad)
                artifacts = executor_state.get("artifacts", artifacts)
                metrics = executor_state.get("metrics", metrics)

                step_feedback = executor_state.get("step_feedback")
                last_executor_state = executor_state
                _accumulate_agent_metrics(core_executor)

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
            reflector_input["memory_context"] = _memory_manager.get_agent_context("Reflector", include_skills=False)
        
        reflector_state: ReflectorState = reflector_app.invoke(reflector_input)

        # Accumulate Reflector token usage into pipeline metrics
        _reflector_tokens = reflector_state.get("token_usage", {})
        _pipeline_metrics["input_tokens"] += _reflector_tokens.get("input_tokens", 0)
        _pipeline_metrics["output_tokens"] += _reflector_tokens.get("output_tokens", 0)
        _pipeline_metrics["total_tokens"] += _reflector_tokens.get("total_tokens", 0)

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

        _pipeline_metrics["elapsed"] = time.time() - _t_start
        print(f"\n{'='*50}")
        print(f"[Pipeline Metrics]")
        print(f"  Time elapsed : {_pipeline_metrics['elapsed']:.1f}s")
        print(f"  ReAct steps  : {_pipeline_metrics['react_steps']}")
        print(f"  Actions      : {_pipeline_metrics['actions']}")
        print(f"  Input tokens : {_pipeline_metrics['input_tokens']}")
        print(f"  Output tokens: {_pipeline_metrics['output_tokens']}")
        print(f"  Total tokens : {_pipeline_metrics['total_tokens']}")
        print(f"{'='*50}")

        return planner_state, last_executor_state, last_evaluator_state, reflector_state, artifacts, metrics, _pipeline_metrics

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

    _session_t_start = time.time()
    _session_metrics = {"react_steps": 0, "actions": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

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
                round_pipeline_metrics,
            ) = run_once(
                user_query,
                workspace_path=workspace_path,
                run_logger=run_logger,
                manage_kernel=False,  # Kernel is managed by run_with_reflection
                manage_memory=False,  # Memory is managed by run_with_reflection
            )

            for k in ("react_steps", "actions", "input_tokens", "output_tokens", "total_tokens"):
                _session_metrics[k] += round_pipeline_metrics.get(k, 0)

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
                # Skip comparison when no meaningful metric is available (e.g., data integration tasks)
                if best_metric_name == "unknown":
                    print(f"[Orchestrator] No quantitative metric available — skipping performance comparison.")
                    last_working_query = user_query
                else:
                    # Compare using the same metric as baseline (consistency)
                    if best_metric_name and best_metric_name in metrics:
                        current_metric_value = float(metrics[best_metric_name])
                        current_metric_name = best_metric_name

                if best_metric_name != "unknown":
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
                _session_elapsed = time.time() - _session_t_start
                print(f"\n{'='*50}")
                print(f"[Session Metrics]")
                print(f"  Reflect rounds : {round_id}")
                print(f"  Total time     : {_session_elapsed:.1f}s")
                print(f"  ReAct steps    : {_session_metrics['react_steps']}")
                print(f"  Actions        : {_session_metrics['actions']}")
                print(f"  Input tokens   : {_session_metrics['input_tokens']}")
                print(f"  Output tokens  : {_session_metrics['output_tokens']}")
                print(f"  Total tokens   : {_session_metrics['total_tokens']}")
                print(f"{'='*50}")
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
                    "session_metrics": {**_session_metrics, "elapsed": _session_elapsed},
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
        _session_elapsed = time.time() - _session_t_start
        print(f"\n{'='*50}")
        print(f"[Session Metrics]")
        print(f"  Reflect rounds : {round_id}")
        print(f"  Total time     : {_session_elapsed:.1f}s")
        print(f"  ReAct steps    : {_session_metrics['react_steps']}")
        print(f"  Actions        : {_session_metrics['actions']}")
        print(f"  Input tokens   : {_session_metrics['input_tokens']}")
        print(f"  Output tokens  : {_session_metrics['output_tokens']}")
        print(f"  Total tokens   : {_session_metrics['total_tokens']}")
        print(f"{'='*50}")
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
            "session_metrics": {**_session_metrics, "elapsed": _session_elapsed},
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


def launch_clustering_preprocessing():
    """Preprocess spatial transcriptomics data for downstream clustering tasks."""
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base_path = "/home/huyuling/eva_Biomni/Biomni/integrated_data"
    preprocess_path = "/home/huyuling/eva_Biomni/Biomni/preprocessed_data"

    log_filename = f"{preprocess_path}/run_log_cluster_{current_datetime}.txt"
    logger = DualLogger(log_filename)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = logger
    sys.stderr = logger

    try:
        print(f"\n{'='*60}")
        print(f"Task: clustering_preprocessing")
        print(f"Timestamp: {current_datetime}")
        print(f"Log file: {log_filename}")
        print(f"{'='*60}")

        user_query = f"""
You are an expert computational biologist agent specializing in spatial transcriptomics. 
Your task is to preprocess the raw spatial transcriptomics dataset located at {base_path}/DLPFC151507.h5ad to prepare it for downstream spatial clustering.

Goal:
- Phase 1: Preprocessing. Perform standard spatial transcriptomics preprocessing (e.g., QC, normalization, log-transformation, and highly variable gene selection) to optimize the data for spatial clustering. 
  Save the processed AnnData object as: {preprocess_path}/{current_datetime}.h5ad
- Phase 2: Evaluation. Validate your preprocessing strategy via evalutation tool. The processed data must achieve an Adjusted Rand Index (ARI) of >= 0.35.

Using tool for evaluation (if tool is unavailable, report the error and stop):
- SELECT and INVOKE the appropriate evaluation tool using the following JSON arguments:
{{
  "data_path": "{preprocess_path}/{current_datetime}.h5ad",
  "ari_threshold": 0.35,
  "ground_truth_col": "Ground_Truth",
  "n_clusters": 7,
  "n_epochs": 500,
  "rad_cutoff": 150,
  "random_state": 2025,
  "n_init": 20
}}
- Check the 'status' returned by the tool. If the status is 'fail' or 'error', report the detailed tool logs and STOP. 
- ONLY if the status is 'success', proceed to generate the final output.

Output Sections (Strict Order):
1. Preprocessing Summary: Briefly detail the analytical steps applied (e.g., minimum counts filtering, normalization method used, number of HVGs retained).
2. Saved File Path: The absolute path to the successfully preprocessed .h5ad file.
3. Evaluation Results: State the final ARI value and provide the path to the generated UMAP plot.
"""

        workspace_path = os.path.dirname(os.path.abspath(__file__))
        run_with_reflection(user_query, workspace_path=workspace_path)

    except Exception as e:
        import traceback
        print(f"✗ Failed: clustering_preprocessing")
        print(f"    Error: {e}")
        traceback.print_exc()

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        logger.close()


def launch_data_integration(folder_name: str):
    """Integrate raw spatial transcriptomics files into a single AnnData h5ad object."""
    base_path = "/mnt/shared-storage-user/huyuling/DLPFC_raw_data"
    merged_path = "/mnt/shared-storage-user/huyuling/DLPFC_integrated_data_origin_BioPrep"
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")

    log_filename = f"{merged_path}/run_log_{folder_name}_{current_datetime}.txt"
    logger = DualLogger(log_filename)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = logger
    sys.stderr = logger

    succeeded, failed = [], []

    try:
        print(f"\n{'='*60}")
        print(f"Processing single folder: {folder_name}")
        print(f"Timestamp: {current_datetime}")
        print(f"Log file: {log_filename}")
        print(f"{'='*60}")

        user_query = f"""
You are a scientific data integration agent for transcriptomics. Assemble the raw datasets located at [{base_path}/{folder_name}] into a standard AnnData format.

Goal:
- Phase 1: Integrate the raw files into an AnnData (.h5ad) object. This MUST be a pure structural assembly step with MAXIMAL data retention. Do NOT perform any preprocessing, filtering, normalization, or value modification. Save the output to: {merged_path}/DLPFC_{folder_name}_{current_datetime}.h5ad
- Phase 2: Run **evaluation** on the integrated data to verify its structural validity and consistency.

Using tool for evaluation (if tool is unavailable, report the error and stop):
- SELECT and INVOKE the appropriate evaluation tool based on the identified data type, such as single-cell data (e.g., scRNA-seq matrix + barcodes), image-based spatial transcriptomics data (e.g., 10x Visium with spatial/ image directory), or sequence-based spatial transcriptomics data (e.g., Stereo-seq/Slide-seq with coordinates but no tissue images)
{{
  "h5ad_path": "{merged_path}/DLPFC_{folder_name}_{current_datetime}.h5ad"
}}

Output Sections (order):
1. Confirmation lines: Briefly state the data type identified, the file formats detected, and the integration method used.
2. Path of successfully integrated file
3. Structure of successfully integrated file: Print the AnnData object representation (e.g., showing n_obs, n_vars, obs, var, obsm, uns).
"""
        workspace_path = os.path.dirname(os.path.abspath(__file__))
        result = run_with_reflection(user_query, workspace_path=workspace_path)

        planner_status = result.get("planner", {}).get("plan_status", "unknown")
        if planner_status == "completed":
            succeeded.append(folder_name)
            print(f"✓ Completed: {folder_name}")
            try:
                # Prefer artifacts list from <solution> JSON (most reliable)
                artifacts_list = result.get("artifacts", []) or []
                final_h5ad = next(
                    (a.get("path") for a in artifacts_list if (a.get("path") or "").endswith(".h5ad")),
                    None,
                )
                # Fall back to regex scan of last_output
                if not final_h5ad:
                    last_output = result.get("executor", {}).get("last_output", "") or ""
                    h5ad_paths = re.findall(r"[^\s'\"]+\.h5ad", last_output)
                    final_h5ad = h5ad_paths[-1] if h5ad_paths else None
                if final_h5ad and os.path.exists(final_h5ad):
                    print(f"  Output file: {final_h5ad}")
                    import anndata
                    adata = anndata.read_h5ad(final_h5ad, backed="r")
                    print(f"  AnnData structure:\n{adata}")
                    adata.file.close()
                elif final_h5ad:
                    print(f"  Output file (not found on disk): {final_h5ad}")
            except Exception as _print_err:
                print(f"  (Could not print output details: {_print_err})")
        else:
            raise RuntimeError(f"Agent execution finished but plan status is '{planner_status}'")

    except Exception as e:
        failed.append({"folder": folder_name, "error": str(e)})
        print(f"✗ Failed: {folder_name}")
        print(f"    Error: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Succeeded: {len(succeeded)} - {succeeded}")
    print(f"Failed: {len(failed)}")

    sys.stdout = original_stdout
    sys.stderr = original_stderr
    logger.close()

    return {"succeeded": succeeded, "failed": failed}


def launch_deconvolution_preprocessing(spatial_data_path: str, sc_reference_path: str):
    """
    Preprocess spatial transcriptomics data for downstream cell deconvolution.

    Args:
        spatial_data_path: Path to the integrated spatial h5ad (output of launch_data_integration).
        sc_reference_path: Path to the single-cell reference h5ad with cell type annotations.
    """
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = os.path.dirname(spatial_data_path)
    spatial_basename = os.path.splitext(os.path.basename(spatial_data_path))[0]
    output_path = f"{output_dir}/{spatial_basename}_deconv_ready_{current_datetime}.h5ad"

    user_query = f"""
You are a scientific data preprocessing agent preparing spatial transcriptomics data for cell type deconvolution.

Input data:
- Spatial transcriptomics (ST) dataset: {spatial_data_path}
- Single-cell RNA-seq reference dataset: {sc_reference_path}
  (The reference must contain a cell type annotation column, typically named 'cell_type' or similar — inspect obs columns to identify it.)

Your goal is to preprocess BOTH datasets so that they are compatible as inputs to standard deconvolution tools (e.g., Cell2location, RCTD, SPOTlight).

**Phase 1 — Inspect inputs**
- Load both h5ad files and print their shapes, obs columns, var columns, and .X data range.
- Identify the cell type annotation column in the reference.
- Check whether .X contains raw counts (integers) or normalized values for both datasets.
  Deconvolution tools require raw counts — if normalized, report this clearly and stop.

**Phase 2 — Preprocessing**
Apply the following steps to BOTH datasets independently:
1. **Gene filtering**: Remove genes expressed in fewer than 10 cells/spots (min_cells=10).
2. **Cell/spot filtering**: Remove cells/spots with fewer than 200 genes detected (min_genes=200).
   For the ST dataset, also remove spots with total counts below the 1st percentile.
3. **Find shared genes**: Compute the intersection of genes present in both datasets.
   ASSERT that the shared gene set contains at least 2000 genes; if not, report and stop.
4. **Subset to shared genes**: Subset both datasets to only the shared genes (preserve raw counts in .X).
5. **Ensure raw counts**: Both datasets must retain integer raw counts in .X after subsetting.
   Do NOT normalize, scale, or log-transform.

**Phase 3 — Annotate and save**
- Add a column 'dataset' to ST obs with value 'spatial'.
- Store the cell type annotation column name in ST .uns['cell_type_col'] (copy from reference).
- Store the list of shared genes in both objects' .uns['shared_genes'].
- Print final shapes and obs/var column summary for both processed datasets.
- Save the processed ST dataset to: {output_path}
- Save the processed reference dataset to: {output_dir}/sc_reference_deconv_ready_{current_datetime}.h5ad

**Output Sections (order):**
1. Input inspection summary (shapes, annotation column, data type)
2. Preprocessing steps applied and cell/gene counts before/after each filter
3. Shared gene count
4. Saved file paths
"""

    log_filename = f"{output_dir}/run_log_deconv_{spatial_basename}_{current_datetime}.txt"
    logger = DualLogger(log_filename)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = logger
    sys.stderr = logger

    try:
        print(f"\n{'='*60}")
        print(f"Task: deconvolution_preprocessing")
        print(f"Spatial: {spatial_data_path}")
        print(f"Reference: {sc_reference_path}")
        print(f"Timestamp: {current_datetime}")
        print(f"Log file: {log_filename}")
        print(f"{'='*60}")

        workspace_path = os.path.dirname(os.path.abspath(__file__))
        run_with_reflection(user_query, workspace_path=workspace_path)

    except Exception as e:
        import traceback
        print(f"✗ Failed: deconvolution_preprocessing")
        print(f"    Error: {e}")
        traceback.print_exc()

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        logger.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Biomni Orchestrator")
    parser.add_argument(
        "--task",
        choices=["cluster", "integrate", "deconvolve"],
        default="cluster",
        help="Task to run: cluster (default), integrate, deconvolve",
    )
    parser.add_argument("--folder", default="151507", help="Folder name for integrate task")
    parser.add_argument("--spatial", help="Path to spatial h5ad for deconvolve task")
    parser.add_argument("--reference", help="Path to scRNA-seq reference h5ad for deconvolve task")
    args = parser.parse_args()

    if args.task == "cluster":
        launch_clustering_preprocessing()
    elif args.task == "integrate":
        launch_data_integration(args.folder)
    elif args.task == "deconvolve":
        if not args.spatial or not args.reference:
            parser.error("--spatial and --reference are required for deconvolve task")
        launch_deconvolution_preprocessing(args.spatial, args.reference)
