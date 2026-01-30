# biomni/memory/__init__.py
"""
Memory module for multi-agent coordination.

This module implements a three-tier memory system:
1. Short-term/Working Memory: Centralized Blackboard (Jupyter Kernel + Structure)
2. Long-term/Experiential Memory: Skill Library (executable code snippets)
3. Long-term/Factual Memory: Knowledge Graph (data schema & domain rules)

Persistence:
- SQLite backend for performance (default)
- JSON backup for portability
- Session management for cross-task tracking
"""

from biomni.memory.blackboard import Blackboard, TraceEntry, VarSlot
from biomni.memory.skill_library import SkillLibrary, Skill
from biomni.memory.knowledge_graph import KnowledgeGraph, DataSchema, DomainRule
from biomni.memory.persistence import (
    PersistenceManager,
    SessionInfo,
    StorageBackend,
    JSONFileBackend,
    SQLiteBackend,
    get_persistence_manager,
)
from biomni.memory.manager import MemoryManager, init_memory, get_memory

__all__ = [
    # Blackboard (short-term)
    "Blackboard",
    "TraceEntry", 
    "VarSlot",
    # Skill Library (long-term experiential)
    "SkillLibrary",
    "Skill",
    # Knowledge Graph (long-term factual)
    "KnowledgeGraph",
    "DataSchema",
    "DomainRule",
    # Persistence
    "PersistenceManager",
    "SessionInfo",
    "StorageBackend",
    "JSONFileBackend",
    "SQLiteBackend",
    "get_persistence_manager",
    # Manager
    "MemoryManager",
    "init_memory",
    "get_memory",
]
