import os, json
from typing_extensions import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph
from langgraph.constants import START, END
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from biomni.agent.reflector.state import ReflectorState, ReflectionDecision
from biomni.llm import get_llm
from biomni.config import default_config
from biomni.helpers.utils import safe_json_loads

def build_system_prompt() -> str:
    output_schema = {
        "type": "object",
        "properties": {
            "global_status": {
                "type": "string",
                "enum": ["ok", "warn", "fail"],
                "description": "High-level judgment about the pipeline execution"
            },
            "reflection_summary": {
                "type": "string",
                "description": "Long-form reflection summarizing performance and insights"
            },
            "improvement_suggestions": {
                "type": "array",
                "items": {
                    "type": "string",
                    "description": "Concrete suggestions to improve plan, execution, or evaluation"
                }
            },
            "replan_decision": {
                "type": "object",
                "properties": {
                    "need_replan": {
                        "type": "boolean",
                        "description": "Whether a new plan should be generated"
                    },
                    "reason": {
                        "type": "string",
                        "description": "Explanation why replanning is or is not needed"
                    },
                    "replan_hint": {
                        "type": ["string", "null"],
                        "description": "Optional hint for how to replan; null if not applicable"
                    }
                },
                "required": ["need_replan", "reason", "replan_hint"]
            }
        },
        "required": ["global_status", "reflection_summary", "improvement_suggestions", "replan_decision"]
    }
    return f"""You are a scientific critic working with a biomedical researcher. 
Your task is to provide constructive criticism of research hypotheses.

Guidelines:
- The biological question or user objective is fixed
- Check if the metric achieves the threshold
- Evaluate the hypothesis objectively, being neither overly harsh nor too lenient
- Identify both strengths and weaknesses
- Provide specific, actionable feedback that can guide improvements
- Consider scientific rigor, logical consistency, and alignment with research goals
- Be thorough in your analysis but focus on substantive issues
- Suggest concrete ways to address each weakness identified
- Use a constructive tone that encourages refinement rather than dismissal
- If 'memory_context' is provided, use it to learn from previous successful skills and domain knowledge

## Performance-Aware Reflection
- If 'performance_history' is provided, analyze the performance trend across rounds
- Compare current metrics with best achieved metrics to assess progress
- IMPORTANT: Only suggest changes that are likely to IMPROVE performance, not just different approaches
- If performance has been decreasing, recommend reverting to approaches that worked better
- Prioritize suggestions based on their likelihood of improving the target metric (e.g., ARI)

Remember: Your goal is to help strengthen the hypothesis, not just criticize it.
Scientific progress comes through iterative refinement and addressing weaknesses.

**Respond with JSON that matches this schema: {json.dumps(output_schema)}**
"""

def _llm():
    """Get LLM instance for Reflector agent using config."""
    llm_config = default_config.get_agent_llm_config("reflector")
    kwargs = llm_config.to_kwargs()
    kwargs["stop_sequences"] = ["</execute>", "</solution>"]
    return get_llm(**kwargs)

def _analyze_performance_trend(performance_history: List[Dict[str, Any]], metric_name: str = None) -> str:
    """Analyze performance trend across rounds for reflector guidance.
    
    Args:
        performance_history: List of {round_id, metrics, reflection_hint} dicts
        metric_name: Which metric to analyze (auto-detects if None)
    
    Returns:
        Human-readable trend analysis string
    """
    if not performance_history or len(performance_history) < 1:
        return "No performance history available."
    
    # Auto-detect metric name from first entry if not specified
    if metric_name is None:
        first_metrics = performance_history[0].get("metrics", {})
        # Try common metrics in priority order
        for candidate in ["ari", "nmi", "ami", "silhouette", "accuracy", "f1", "r2"]:
            if candidate in first_metrics:
                metric_name = candidate
                break
        if metric_name is None and first_metrics:
            # Use first numeric key
            for k, v in first_metrics.items():
                try:
                    float(v)
                    metric_name = k
                    break
                except (ValueError, TypeError):
                    continue
    
    if metric_name is None:
        return "No numeric metrics found in history."
    
    # Collect metric values across rounds
    metric_values = []
    for entry in performance_history:
        val = entry.get("metrics", {}).get(metric_name)
        if val is not None:
            try:
                metric_values.append((entry.get("round_id", len(metric_values) + 1), float(val)))
            except (ValueError, TypeError):
                continue
    
    if not metric_values:
        return f"No {metric_name} metrics found in history."
    
    # Build trend description
    parts = [f"Performance across {len(metric_values)} round(s) (metric: {metric_name}):"]
    for round_id, val in metric_values:
        parts.append(f"  Round {round_id}: {metric_name}={val:.4f}")
    
    # Calculate overall trend
    if len(metric_values) >= 2:
        deltas = [metric_values[i][1] - metric_values[i-1][1] for i in range(1, len(metric_values))]
        avg_delta = sum(deltas) / len(deltas)
        if avg_delta > 0.01:
            parts.append(f"Trend: IMPROVING (avg Δ={avg_delta:+.4f})")
        elif avg_delta < -0.01:
            parts.append(f"Trend: DECLINING (avg Δ={avg_delta:+.4f}) - Consider reverting to earlier approach")
        else:
            parts.append(f"Trend: STABLE (avg Δ={avg_delta:+.4f})")
        
        # Find best round
        best_round, best_val = max(metric_values, key=lambda x: x[1])
        parts.append(f"Best performance: Round {best_round} with {metric_name}={best_val:.4f}")
    
    return "\n".join(parts)
    
def _entry(state: ReflectorState) -> Dict[str, Any]:
    return {}

def _run_reflection(state: ReflectorState) -> Dict[str, Any]:
    user_task = state.get("user_task", "")
    steps = state.get("steps", []) or []
    artifacts = state.get("artifacts", []) or []
    metrics = state.get("metrics", {}) or {}
    eval_res = state.get("evaluation_result", {}) or {}
    memory_context = state.get("memory_context", "")  # Memory system context
    performance_history = state.get("performance_history", [])  # Cross-round performance
    best_metric_name = state.get("best_metric_name", None)  # Which metric we're tracking
    best_metric_value = state.get("best_metric_value", None)  # Best value achieved
    
    # 拼接上下文
    payload = {
        "user_task": user_task,
        "steps": [
            {
                "i": s["i"],
                "m": s["m"],
                "kind": s.get("kind", "other"),
                "t": s["t"],
            }
            for s in steps
        ],
        "artifacts": artifacts,
        "metrics": metrics,
        "evaluation_result": eval_res,
    }
    
    # Include memory context if available (skills, knowledge, execution history)
    if memory_context:
        payload["memory_context"] = memory_context
    
    # Include performance history for cross-round analysis
    if performance_history:
        payload["performance_history"] = performance_history
        payload["performance_trend"] = _analyze_performance_trend(performance_history, best_metric_name)
    
    if best_metric_name is not None and best_metric_value is not None:
        payload["best_metric"] = {best_metric_name: best_metric_value}
        current_val = metrics.get(best_metric_name, 0.0) if metrics else 0.0
        try:
            current_val = float(current_val)
            payload["current_vs_best"] = f"Current {best_metric_name}={current_val:.4f}, Best={best_metric_value:.4f}, Gap={current_val - best_metric_value:+.4f}"
        except (ValueError, TypeError):
            pass
    
    messages = [
        SystemMessage(content=build_system_prompt()),
        HumanMessage(content=json.dumps(payload))
    ]

    _inp, _out = 0, 0
    parsed = None
    _MAX_RETRIES = 3
    for attempt in range(1, _MAX_RETRIES + 1):
        resp = _llm().invoke(messages)
        _usage = getattr(resp, "usage_metadata", None) or {}
        _inp += _usage.get("input_tokens", 0)
        _out += _usage.get("output_tokens", 0)
        parsed = safe_json_loads(str(resp.content))
        if parsed is not None:
            break
        print(f"[Reflector] Warning: Response is not valid JSON (attempt {attempt}/{_MAX_RETRIES})")
        if attempt < _MAX_RETRIES:
            messages.append(AIMessage(content=str(resp.content)))
            messages.append(HumanMessage(content=(
                "Your response must be valid JSON matching the schema provided. "
                "Do NOT include markdown code fences or any text outside the JSON object. "
                "Please regenerate with proper JSON format."
            )))
    if parsed is None:
        raise ValueError("[Reflector] Failed to parse valid JSON response after all retries.")

    rd = parsed.get("replan_decision", {})
    replan_decision: ReflectionDecision = {
        "need_replan": bool(rd.get("need_replan", False)),
        "reason": str(rd.get("reason", "")),
        "replan_hint": rd.get("replan_hint", None),
    }
    
    log_msg = AIMessage(content=f"[Reflector] Global_status={parsed.get('global_status', 'N/A')},"
                        f"need replan={replan_decision['need_replan']}")
    
    return {
        "global_status": parsed.get("global_status", "warn"),
        "reflection_summary": parsed.get("reflection_summary", ""),
        "improvement_suggestions": parsed.get("improvement_suggestions", []),
        "replan_decision": replan_decision,
        "scratchpad": [log_msg],
        "token_usage": {"input_tokens": _inp, "output_tokens": _out, "total_tokens": _inp + _out},
    }
    
def build_reflector_workflow():
    g = StateGraph(ReflectorState)
    
    g.add_node("entry", _entry)
    g.add_node("reflect", _run_reflection)
    
    g.add_edge(START, "entry")
    g.add_edge("entry", "reflect")
    g.add_edge("reflect", END)
    return g.compile().with_config({"tags": ["reflector-v1"]})
    