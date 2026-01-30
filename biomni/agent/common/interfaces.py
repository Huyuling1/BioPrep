from typing_extensions import Protocol, Literal
from .state import AgentState

class Node(Protocol):
    def __call__(self, state: AgentState) -> AgentState: ...

RouterOutput = Literal["plan", "execute", "evaluate", "end"]