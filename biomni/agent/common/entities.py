from typing_extensions import TypedDict, List, Optional, Literal
# from typing_extensions import NotRequired


class AtomicTask(TypedDict, total=False):
    # The atomic task that needs to be done to implement the step, meaning a single diff edit in the file it self that should be executed
    atomic_task: str
    # Extract from the research any additional context that can be useful to know to complete this task
    additional_context: str  # default "" in usage


class ImplementationTask(TypedDict, total=False):
    # The file path to be affected by the implementation step
    file_path: str
    # The description of the logical task of what we want to achieve by editing or creating the file
    logical_task: str
    # The atomic tasks that need to be done to implement the step
    atomic_tasks: List[AtomicTask]


class ImplementationPlan(TypedDict, total=False):
    # The list of tasks that need to be done to implement the plan
    tasks: List[ImplementationTask]
    
class Artifact(TypedDict, total=False):
    kind: Literal["intermediate", "data", "model", "report", "figure", "log"]
    path: str                          # 产物所在路径（相对/绝对）
    summary: Optional[str]          # 便于人看的一句话摘要
    created_at: Optional[str]       # ISO 时间字符串