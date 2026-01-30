from typing_extensions import TypedDict, List, Dict, Any, Optional, Literal, Annotated
from langgraph.graph import add_messages
from langchain_core.messages import AnyMessage
from biomni.agent.planner.state import PlanStep
from biomni.agent.common.entities import Artifact  # 和 Executor/Evaluator 统一

MemoryContext = Dict[str, Any]
class ReflectionDecision(TypedDict, total=False):
    """给 Orchestrator / Planner 的重规划决策。"""
    need_replan: bool              # 是否需要重新规划 / 再跑一轮
    reason: str                    # 为什么要 / 不要重规划
    replan_hint: Optional[str]     # 如果需要，给 Planner 的提示（prompt 片段）

class ReflectorState(TypedDict, total=False):
    # --- 来自 Orchestrator 的输入 ---
    user_task: str                             # 原始用户任务文本
    steps: List[PlanStep]                      # 完整的计划（含 m, kind）
    artifacts: List[Artifact]                  # Executor / Evaluator 产生的所有产物
    metrics: Dict[str, Any]                    # 全局 metrics（累积）
    evaluation_result: Dict[str, Any]          # Evaluator 特定评测结果（如 ARI 等）
    
    # 可选：方便反思使用的额外上下文
    planner_scratchpad: Optional[List[AnyMessage]]       # Planner 的历史对话（只读）
    executor_scratchpad: Optional[List[AnyMessage]]      # Executor 的历史（只读）
    evaluator_scratchpad: Optional[List[AnyMessage]]     # Evaluator 的历史（只读）

    # --- Reflector 自己的对话 / 思考 ---
    scratchpad: Annotated[List[AnyMessage], add_messages]

    # --- Memory context from MemoryManager (injected by Orchestrator) ---
    memory_context: Optional[MemoryContext]              # 记忆系统上下文：技能库、知识图谱、执行轨迹
    
    # --- Performance tracking for reflection learning ---
    performance_history: Optional[List[Dict[str, Any]]]  # [{round: 1, metrics: {...}}, ...] 每轮的性能历史
    best_metric_name: Optional[str]                      # 正在追踪的指标名称 (e.g., "ari", "nmi")
    best_metric_value: Optional[float]                   # 该指标的历史最佳值
    
    # 额外输入
    execution_result: Optional[str]            # Executor 的执行总结
    evaluation_result: Optional[str]           # Evaluator 的评估总结
    plan_status: Optional[str]                 # Planner 的计划状态
    
    # --- 输出给用户和 Orchestrator 的结果 ---
    reflection_summary: Optional[str]          # 面向用户/人类的总结 + 建议（长文本）
    improvement_suggestions: List[str]         # 列表形式的改进点（可写进报告）
    replan_decision: Optional[ReflectionDecision]
    global_status: Optional[Literal["ok", "warn", "fail"]]  # 对整个流水线的总体判断