from typing_extensions import TypedDict, Optional, List, Dict
from langchain_core.messages import BaseMessage

class AgentState(TypedDict, total=False):
    messages: List[BaseMessage]              # 历史对话
    next_step: Optional[str]                 # 路由标记：'plan' | 'execute' | 'evaluate' | 'end'
    plan_signature: Optional[str]
    plan_summary: Optional[Dict]             # {'steps': [...], 'knobs': {...}}
    metrics: Optional[Dict[str, float]]
    changelog: Optional[List[str]]
    user_task: Optional[str]
    # 供 executor 暂存最近一次 <execute> 的原始输出与图像
    last_observation: Optional[str]
    last_execution_images: Optional[List[str]]