# biomni/memory/blackboard.py
"""
Short-term / Working Memory: Centralized Blackboard.

The Blackboard serves as:
1. Cross-agent variable sharing via Jupyter Kernel
2. Execution trace storage
3. Pending feedback/evaluation queues

This implements the "Blackboard" pattern from memory_categories.md.
"""

from __future__ import annotations
import os
from typing import Any, Dict, List, Optional, Literal
from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class VarSlot:
    """A variable slot in the blackboard."""
    name: str
    dtype: str
    created_by: Literal["Planner", "Executor", "Evaluator", "Reflector", "User"]
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    description: str = ""
    is_artifact: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VarSlot":
        return cls(**data)


@dataclass
class TraceEntry:
    """A single execution trace entry."""
    timestamp: str
    agent: Literal["Planner", "Executor", "Evaluator", "Reflector"]
    action_type: Literal["execute", "plan", "evaluate", "reflect"]
    code: Optional[str] = None
    output: Optional[str] = None
    success: bool = True
    step_idx: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraceEntry":
        return cls(**data)


class BlackboardState:
    """Internal state container for the Blackboard."""
    
    def __init__(self):
        self.user_task: str = ""
        self.var_slots: Dict[str, VarSlot] = {}
        self.trace_entries: List[TraceEntry] = []
        self.pending_feedback: Optional[Dict[str, Any]] = None
        self.pending_evaluation: Optional[Dict[str, Any]] = None
        self.max_traces: int = 100
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_task": self.user_task,
            "var_slots": {k: v.to_dict() for k, v in self.var_slots.items()},
            "trace_entries": [t.to_dict() for t in self.trace_entries],
            "pending_feedback": self.pending_feedback,
            "pending_evaluation": self.pending_evaluation,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BlackboardState":
        state = cls()
        state.user_task = data.get("user_task", "")
        state.var_slots = {
            k: VarSlot.from_dict(v) for k, v in data.get("var_slots", {}).items()
        }
        state.trace_entries = [
            TraceEntry.from_dict(t) for t in data.get("trace_entries", [])
        ]
        state.pending_feedback = data.get("pending_feedback")
        state.pending_evaluation = data.get("pending_evaluation")
        return state


class Blackboard:
    """
    Centralized Blackboard for short-term memory.
    
    The Blackboard integrates with the shared Jupyter Kernel to provide:
    - Variable registration and tracking
    - Execution traces
    - Cross-agent communication queues
    
    Usage:
        bb = get_blackboard()
        bb.initialize(user_task)
        
        # Register a variable
        bb.register_var("adata", "AnnData", "Executor", "Loaded dataset")
        
        # Add execution trace
        bb.add_trace(TraceEntry(...))
        
        # Cross-agent communication
        bb.set_pending_feedback(feedback)
        feedback = bb.consume_pending_feedback()
    """
    
    _instance: Optional["Blackboard"] = None
    
    def __init__(self):
        self._state = BlackboardState()
        self._initialized = False
    
    @classmethod
    def get_instance(cls) -> "Blackboard":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def initialize(self, user_task: str):
        """Initialize the blackboard for a new task."""
        self._state = BlackboardState()
        self._state.user_task = user_task
        self._initialized = True
    
    def register_var(
        self,
        name: str,
        dtype: str,
        created_by: Literal["Planner", "Executor", "Evaluator", "Reflector", "User"],
        description: str = "",
        is_artifact: bool = False,
    ):
        """Register a variable in the blackboard."""
        self._state.var_slots[name] = VarSlot(
            name=name,
            dtype=dtype,
            created_by=created_by,
            description=description,
            is_artifact=is_artifact,
        )
    
    def get_var(self, name: str) -> Optional[VarSlot]:
        """Get variable metadata."""
        return self._state.var_slots.get(name)
    
    def list_vars(self) -> List[VarSlot]:
        """List all registered variables."""
        return list(self._state.var_slots.values())
    
    def add_trace(self, trace: TraceEntry):
        """Add an execution trace entry."""
        self._state.trace_entries.append(trace)
        self._consolidate_traces()
    
    def _consolidate_traces(self):
        """Consolidate traces if exceeding max limit."""
        if len(self._state.trace_entries) > self._state.max_traces:
            # Keep only the most recent traces
            self._state.trace_entries = self._state.trace_entries[-self._state.max_traces:]
    
    def get_recent_traces(self, n: int = 10) -> List[TraceEntry]:
        """Get the most recent traces."""
        return self._state.trace_entries[-n:]
    
    def get_traces_by_agent(self, agent: str) -> List[TraceEntry]:
        """Get traces by agent."""
        return [t for t in self._state.trace_entries if t.agent == agent]
    
    # Cross-agent communication
    def set_pending_feedback(self, feedback: Dict[str, Any]):
        """Set pending feedback for Planner."""
        self._state.pending_feedback = feedback
    
    def consume_pending_feedback(self) -> Optional[Dict[str, Any]]:
        """Consume pending feedback (Planner calls this)."""
        feedback = self._state.pending_feedback
        self._state.pending_feedback = None
        return feedback
    
    def set_pending_evaluation(self, evaluation: Dict[str, Any]):
        """Set pending evaluation for Reflector."""
        self._state.pending_evaluation = evaluation
    
    def consume_pending_evaluation(self) -> Optional[Dict[str, Any]]:
        """Consume pending evaluation (Reflector calls this)."""
        evaluation = self._state.pending_evaluation
        self._state.pending_evaluation = None
        return evaluation
    
    def to_prompt_context(self) -> str:
        """Generate context string for agent prompts."""
        lines = []
        
        # Variables
        if self._state.var_slots:
            lines.append("### Active Variables:")
            for var in self._state.var_slots.values():
                lines.append(f"- `{var.name}` ({var.dtype}): {var.description}")
        
        # Recent traces summary
        recent = self.get_recent_traces(5)
        if recent:
            lines.append("\n### Recent Execution History:")
            for t in recent:
                status = "✓" if t.success else "✗"
                lines.append(f"- [{status}] {t.agent}: {t.action_type} (step {t.step_idx})")
        
        return "\n".join(lines) if lines else "No active context."
    
    @property
    def _state_dict(self) -> Dict[str, Any]:
        """Get state as dictionary (for persistence)."""
        return self._state.to_dict()


# Global accessor
def get_blackboard() -> Blackboard:
    """Get the global blackboard instance."""
    return Blackboard.get_instance()
