from typing import List, Dict, Optional, Literal, Annotated, Any
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

# Forward reference to avoid circular import
# MemoryContext is defined in biomni.agent.memory.state
MemoryContext = Dict[str, Any]

class PlanStep(TypedDict, total=False):
    """
    One checklist step in the planner.

    i    : 1-based index in the textual checklist
    m    : mark: ' ' (unseen), '✓' (success), '✗' (failed)
    t    : full text of the step (can include merged bullet lines)
    kind : semantic type, used by Orchestrator to route to Executor/Evaluator
           - "preprocess" : data loading / QC / normalization / graph / clustering / saving
           - "evaluate"   : evaluation / metrics / plots / threshold checking
           - "other"      : anything else (reporting, summary, etc.)
    """
    i: int
    m: str
    t: str
    kind: Literal["preprocess", "evaluate", "other"]

class StepFeedback(TypedDict, total=False):
    step_idx: int                  # 0-based
    mark: Literal["✓", "✗"]
    message: str                   # Executor feedback summary
    completed_idxs: List[int]      # 已成功步骤的索引集合（0-based，全局）

class PlannerState(TypedDict, total=False):
    # Scratchpad = conversation history (User / Planner internal logs)
    scratchpad: Annotated[List[AnyMessage], add_messages]
    # Structured steps extracted from checklist
    steps: List[PlanStep]
    # Next step instructions for Executor
    next_step_idx: int
    next_step_hint: Optional[str]
    # original plan
    plan_text: Optional[str]
    # Planner lifecycle status
    plan_status: Literal["planning", "executing", "completed", "failed"]
    # Per-step retry counters
    step_retry_counts: Dict[int, int]
    # Latest feedback from Executor
    last_feedback: Optional[StepFeedback]
    # Memory context from long-term memory graph
    memory_context: Optional[MemoryContext]
