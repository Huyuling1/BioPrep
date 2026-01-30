from typing_extensions import TypedDict, Annotated, Optional, List, Dict, Any, Literal
from langgraph.graph import add_messages
from langchain_core.messages import AnyMessage
from biomni.agent.planner.state import PlanStep
from biomni.agent.common.entities import Artifact  # 你前面已经定义过

# Forward reference to avoid circular import
MemoryContext = Dict[str, Any]

class StepFeedback(TypedDict, total=False):
    step_idx: int                      # 对应 PlannerState.steps 的索引（0-based）
    mark: Literal["✓", "✗"]           # 执行结果
    message: str                       # 简短说明（error summary / success note）
    completed_idxs: List[int]          # 所有已成功的步骤索引（0-based，全局）

class EvaluatorState(TypedDict, total=False):
    # === 来自 Planner / Orchestrator 的输入 ===
    user_task: str                     # 原始用户任务（大 query）
    eval_steps: List[PlanStep]              # Planner 中 kind == "evaluate" 的 steps 子集
    # 可选：整体 checklist 文本，给 A1Evaluator 作为全局上下文
    plan_text: Optional[str]

    # 阈值 / 规则：Evaluator 调 grade 时用
    # 例如: {"ari_min": 0.6, "nmi_min": 0.5}
    eval_config: Dict[str, Any]

    # === 数据与指标 ===
    artifacts: List[Artifact]          # Executor 输出的预处理产物（文件路径、图像等）
    metrics: Dict[str, Any]            # 当前已有指标（包含 Executor 阶段 + Evaluator 更新）

    # === scratchpad: 评测过程的日志 / 轨迹 ===
    scratchpad: Annotated[List[AnyMessage], add_messages]

    # === Evaluator 输出 / 给 Planner 的关键信息 ===
    evaluation_result: Optional[Dict[str, Any]]   # 结构化评测结果（比如所有指标）
    evaluation_summary: Optional[str]             # 一段自然语言总结（给用户展示）
    output_paths: List[str]                       # 所有评测产物文件路径
    last_raw_result: Optional[Dict[str, Any]]     # A1Evaluator 的原始输出

    # ==== 返回给 Planner 的判决 ====
    step_feedback: Optional[StepFeedback]         # { step_idx, mark("✓"/"✗"), message }
    
    # --- Memory system fields (for cross-agent state persistence) ---
    last_code: Optional[str]                      # 最近一次评估执行的代码
    last_output: Optional[str]                    # 最近一次评估执行的输出
    
    # --- 长时记忆上下文 ---
    memory_context: Optional[MemoryContext]       # 从记忆图检索的相关上下文（如历史指标基线）
