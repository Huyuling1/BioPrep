# # biomni/agent/executor/state.py
# from typing import TypedDict, Annotated, Optional, List
# from langgraph.graph import add_messages
# from langgraph.graph.message import Messages
# from langchain_core.messages import AnyMessage
# from pydantic import Field  # 仅用于 Description，不再继承 BaseModel

# from agent.common.entities import ImplementationPlan


# # ========= diff structures =========
# class DiffTask(TypedDict, total=False):
#     # The exact snippet to be replaced
#     original_code_snippet: str
#     # Detailed edit instruction
#     task_description: str


# class Diffs(TypedDict, total=False):
#     # The list of code modifications to apply
#     diffs: List[DiffTask]


# # ========= message merge helper =========
# def add_messages_with_clear(left: Messages, right: Messages) -> Messages:
#     """
#     当右侧为空（None或[]）时清空历史。
#     否则按标准 add_messages 合并（LangGraph 的标准行为）。
#     """
#     if right is None or not right:
#         return []
#     return add_messages(left, right)


# # ========= main executor state =========
# class ExecutorState(TypedDict, total=False):
#     # The implementation plan to be executed
#     implementation_plan: Optional[ImplementationPlan]

#     # Cursor indices
#     current_task_idx: Optional[int]
#     current_atomic_task_idx: Optional[int]

#     # The diffs to be applied to the codebase
#     diffs: Optional[Diffs]

#     # Research scratchpad for each atomic implementation
#     atomic_implementation_research: Annotated[List[AnyMessage], add_messages_with_clear]

#     # Snapshot of the current codebase structure (from get_files_structure)
#     codebase_structure: Optional[str]

#     # The current content of the file being edited
#     current_file_content: Optional[str]

# ========================================================
# from typing import Annotated, Optional, List, Dict, Any, Literal
from typing_extensions import TypedDict, Annotated, Optional, List, Dict, Any, Literal
from langgraph.graph import add_messages
from langchain_core.messages import AnyMessage
from biomni.agent.planner.state import PlanStep
from biomni.agent.common.entities import Artifact  # 你前面已经定义过

# Formatted context string injected by orchestrator (skill library context)
MemoryContext = str

class StepFeedback(TypedDict, total=False):
    step_idx: int                      # 对应 PlannerState.steps 的索引（0-based）
    mark: Literal["✓", "✗"]           # 执行结果
    message: str                       # 简短说明（error summary / success note）
    completed_idxs: List[int]          # 所有已成功的步骤索引（0-based，全局）

class ExecutorState(TypedDict, total=False):
    # --- 来自 Planner / Orchestrator 的输入 ---
    user_task: str                     # 原始用户任务的完整描述（大 query）
    steps: List[PlanStep]              # 与 Planner 共享的结构化 steps（只读，用于给 A1 参考）
    current_step_idx: int              # 当前要执行的 step 索引（0-based）
    current_step_hint: str             # 当前 step 的自然语言描述（单行或多行）
    # 可选：为了给执行 LLM 更多上下文，你可以传入 full plan 文本
    plan_text: Optional[str]           # checklist 原文（如果 Orchestrator 想一起给）
    # --- 执行过程的 scratchpad / 轨迹 ---
    scratchpad: Annotated[List[AnyMessage], add_messages]
    # （Executor 自己用的思考 / tool-calls 记录，和 Planner 的 scratchpad 分离）
    # --- 产物与指标 ---
    artifacts: List[Artifact]          # 中间/最终产生的文件、图像、模型等
    metrics: Dict[str, Any]            # 任意结构的指标字典（例如 {"ari": 0.73, "status": "ok"}）
    # --- 本步执行结果（给 Orchestrator / Planner 用）---
    step_feedback: Optional[StepFeedback]    # Executor 对本步的"判决"
    execution_summary: Optional[str]         # 对本步执行的自然语言总结（可给用户展示）
    
    # --- Memory system fields (for cross-agent state persistence) ---
    last_code: Optional[str]                 # 最近一次执行的代码片段
    last_output: Optional[str]               # 最近一次执行的输出结果
    
    # --- 长时记忆上下文 ---
    memory_context: Optional[MemoryContext]  # 从记忆图检索的相关上下文
