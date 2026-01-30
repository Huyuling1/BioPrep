from typing_extensions import Literal
from .state import AgentState

def main_router(state: AgentState) -> Literal["plan", "execute", "evaluate", "end"]:
    nxt = state.get("next_step")
    if nxt in {"plan", "execute", "evaluate", "end"}:
        return nxt  # 由各子节点设置
    # 默认回到 plan
    return "plan"