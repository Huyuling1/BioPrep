# biomni/memory/manager.py
"""
Memory Manager: Unified interface for the three-tier memory system.

This module integrates:
1. Short-term/Working Memory: Blackboard (Jupyter Kernel based)
2. Long-term/Experiential Memory: Skill Library
3. Long-term/Factual Memory: Knowledge Graph

The MemoryManager provides:
- Unified initialization for orchestrator
- Cross-memory coordination (e.g., extracting skills from traces)
- Memory-as-Action: Explicit tool calls for memory operations
- Memory Evolution: Consolidation, forgetting, and Hebbian updates
- **Persistence**: Cross-session and cross-task memory persistence

References:
- memory_categories.md: Three-tier memory architecture
- idea.md: Graph Plasticity and Dual-Policy Architecture
"""

from __future__ import annotations
import os
from typing import Any, Dict, List, Optional, Literal, Tuple
from datetime import datetime

from biomni.memory.blackboard import Blackboard, TraceEntry, VarSlot, get_blackboard
from biomni.memory.skill_library import SkillLibrary, Skill
from biomni.memory.knowledge_graph import KnowledgeGraph, DataSchema, DomainRule
from biomni.memory.persistence import (
    PersistenceManager, 
    SessionInfo,
    get_persistence_manager,
)


class MemoryManager:
    """
    Unified memory manager for the multi-agent system.
    
    This class coordinates the three-tier memory system and provides
    a single interface for all agents to interact with memory.
    
    Architecture:
    ```
    ┌─────────────────────────────────────────────────────────────┐
    │                     MemoryManager                           │
    │  ┌─────────────────────────────────────────────────────────┐│
    │  │ SHORT-TERM: Blackboard                                  ││
    │  │ - Current task context                                  ││
    │  │ - Active variables (in Jupyter Kernel)                  ││
    │  │ - Execution traces                                      ││
    │  │ - Cross-agent communication slots                       ││
    │  └─────────────────────────────────────────────────────────┘│
    │                         ↕                                    │
    │  ┌─────────────────────────────────────────────────────────┐│
    │  │ LONG-TERM: Skill Library + Knowledge Graph              ││
    │  │ - Reusable code skills (Hebbian-weighted)               ││
    │  │ - Data schemas and domain rules                         ││
    │  │ - Graph-structured knowledge with plasticity            ││
    │  └─────────────────────────────────────────────────────────┘│
    └─────────────────────────────────────────────────────────────┘
    ```
    
    Usage in orchestrator.py:
    ```python
    from biomni.memory.manager import MemoryManager
    
    # Initialize at start of run_once()
    memory = MemoryManager.initialize(user_task, workspace_path)
    
    # In executor/evaluator/reflector
    context = memory.get_agent_context("Executor")
    memory.record_execution(code, output, success, step_idx)
    
    # At end of task
    memory.finalize()
    ```
    """
    
    _instance: Optional["MemoryManager"] = None
    
    def __init__(
        self,
        workspace_path: str = ".",
        user_task: str = "",
        use_sqlite: bool = True,
        restore_previous: bool = True,
    ):
        """
        Initialize the memory manager.
        
        Args:
            workspace_path: Base path for persistent storage
            user_task: The user's task description
            use_sqlite: Use SQLite backend for better performance (default: True)
            restore_previous: Restore skills/knowledge from previous sessions (default: True)
        """
        self._workspace_path = workspace_path
        self._user_task = user_task
        
        storage_dir = os.path.join(workspace_path, ".biomni")
        os.makedirs(storage_dir, exist_ok=True)
        
        # Initialize persistence layer FIRST
        self._persistence = PersistenceManager(
            base_dir=storage_dir,
            use_sqlite=use_sqlite,
        )
        
        # Start a new session
        self._session = self._persistence.start_session(user_task)
        
        # Initialize the three memory tiers
        self._blackboard = get_blackboard()
        self._blackboard.initialize(user_task)
        
        # Initialize skill library (with optional restore)
        self._skill_library = SkillLibrary(
            storage_path=os.path.join(storage_dir, "skill_library.json")
        )
        if restore_previous:
            self._restore_skills_from_persistence()
        
        # Initialize knowledge graph (with optional restore)
        self._knowledge_graph = KnowledgeGraph(
            storage_path=os.path.join(storage_dir, "knowledge_graph.json")
        )
        if restore_previous:
            self._restore_knowledge_from_persistence()
        
        # Track accessed nodes for Hebbian updates
        self._session_accessed_nodes: List[str] = []

        # Ordered list of skill_ids extracted in this run (for PPR co-occurrence)
        self._current_run_skill_ids: List[str] = []
        # Snapshot index: skills before this index have already been updated with performance delta
        self._eval_snapshot_idx: int = 0
        # Best metric value seen so far within this run (for per-evaluate delta)
        self._run_best_metric: float = 0.0

        # Track per-round metrics for performance comparison
        self._round_metrics: List[Dict[str, Any]] = []
        self._current_reflection_hint: Optional[str] = None
    
    def _restore_skills_from_persistence(self):
        """Restore skills from persistence layer if available."""
        try:
            saved_skills = self._persistence.load_skills()
            if saved_skills and "skills" in saved_skills:
                for sid, sdata in saved_skills["skills"].items():
                    if sid not in self._skill_library._skills:
                        self._skill_library._skills[sid] = Skill.from_dict(sdata)
                if "ppr_graph" in saved_skills:
                    from biomni.memory.skill_library import PPRSkillGraph
                    restored_graph = PPRSkillGraph.from_dict(saved_skills["ppr_graph"])
                    for key, edge in restored_graph._edges.items():
                        if key not in self._skill_library._ppr_graph._edges:
                            self._skill_library._ppr_graph._edges[key] = edge
                    self._skill_library._ppr_graph._graph_cache.clear()
                print(f"[MemoryManager] Restored {len(saved_skills['skills'])} skills from persistence")
        except Exception as e:
            print(f"[MemoryManager] Warning: Failed to restore skills: {e}")
    
    def _restore_knowledge_from_persistence(self):
        """Restore knowledge graph from persistence layer if available."""
        try:
            saved_kg = self._persistence.load_knowledge_graph()
            if saved_kg:
                # Merge schemas
                for sid, sdata in saved_kg.get("schemas", {}).items():
                    if sid not in self._knowledge_graph._schemas:
                        self._knowledge_graph._schemas[sid] = DataSchema.from_dict(sdata)
                # Merge rules
                for rid, rdata in saved_kg.get("rules", {}).items():
                    if rid not in self._knowledge_graph._rules:
                        self._knowledge_graph._rules[rid] = DomainRule.from_dict(rdata)
                self._knowledge_graph._rebuild_adjacency()
                print(f"[MemoryManager] Restored knowledge graph from persistence")
        except Exception as e:
            print(f"[MemoryManager] Warning: Failed to restore knowledge: {e}")
    
    @classmethod
    def initialize(
        cls,
        user_task: str,
        workspace_path: str = ".",
        use_sqlite: bool = True,
        restore_previous: bool = True,
    ) -> "MemoryManager":
        """
        Initialize a new memory manager session.
        
        This should be called at the start of run_once() in orchestrator.py.
        
        Args:
            user_task: The user's task description
            workspace_path: Base path for persistent storage
            use_sqlite: Use SQLite backend for performance (default: True)
            restore_previous: Restore memory from previous sessions (default: True)
        
        Returns:
            MemoryManager instance
        """
        cls._instance = cls(
            workspace_path=workspace_path, 
            user_task=user_task,
            use_sqlite=use_sqlite,
            restore_previous=restore_previous,
        )
        print(f"[MemoryManager] Initialized for task (session: {cls._instance._session.session_id})")
        return cls._instance
    
    @classmethod
    def get_instance(cls) -> Optional["MemoryManager"]:
        """Get the current memory manager instance."""
        return cls._instance
    
    # ========================================================================
    # Properties for accessing individual memory components
    # ========================================================================
    
    @property
    def blackboard(self) -> Blackboard:
        """Access the short-term blackboard memory."""
        return self._blackboard
    
    @property
    def skills(self) -> SkillLibrary:
        """Access the long-term skill library."""
        return self._skill_library
    
    @property
    def knowledge(self) -> KnowledgeGraph:
        """Access the long-term knowledge graph."""
        return self._knowledge_graph
    
    @property
    def persistence(self) -> PersistenceManager:
        """Access the persistence layer."""
        return self._persistence
    
    @property
    def session(self) -> SessionInfo:
        """Get current session info."""
        return self._session
    
    # ========================================================================
    # Unified Context Generation for Agents
    # ========================================================================
    
    def get_agent_context(
        self,
        agent: Literal["Planner", "Executor", "Evaluator", "Reflector"],
        include_skills: bool = True,
        include_knowledge: bool = True,
        skill_tags: List[str] = None,
        max_skills: int = 5,
    ) -> str:
        """
        Generate context string for an agent's prompt.
        
        This implements "Memory-as-Action" from memory_categories.md:
        "允许智能体通过显式工具调用来主动检索或更新共享记忆"
        
        Args:
            agent: Which agent is requesting context
            include_skills: Whether to include relevant skills
            include_knowledge: Whether to include knowledge graph context
            skill_tags: Tags to filter skills (inferred from task if None)
            max_skills: Maximum skills to include
        
        Returns:
            Formatted context string for prompt injection
        """
        parts = [
            "# Memory Context",
            "",
        ]
        
        # 1. Blackboard context (short-term)
        parts.append("## Short-term Working Memory (Blackboard)")
        parts.append(self._blackboard.to_prompt_context())
        parts.append("")
        
        # 2. Skill library context (long-term experiential)
        if include_skills:
            parts.append("## Long-term Skill Library")
            # Infer tags from task if not provided
            if skill_tags is None:
                skill_tags = self._infer_skill_tags_from_task()
            parts.append(self._skill_library.to_prompt_context(
                tags=skill_tags,
                max_skills=max_skills,
                query=self._user_task,  # enables embedding + PPR retrieval
            ))
            parts.append("")
        
        # 3. Knowledge graph context (long-term factual)
        if include_knowledge:
            parts.append("## Long-term Knowledge Graph")
            if agent in ("Executor", "Evaluator"):
                parts.append(self._knowledge_graph.get_preprocessing_context())
            else:
                parts.append(self._knowledge_graph.to_prompt_context())
            parts.append("")
        
        return "\n".join(parts)
    
    def _infer_skill_tags_from_task(self) -> List[str]:
        """Infer relevant skill tags from the current task."""
        tags = []
        task_lower = self._user_task.lower()
        
        if "preprocess" in task_lower or "clean" in task_lower:
            tags.extend(["preprocessing", "quality_control"])
        if "cluster" in task_lower:
            tags.append("clustering")
        if "spatial" in task_lower:
            tags.append("spatial_analysis")
        if "evaluat" in task_lower or "ari" in task_lower:
            tags.append("evaluation")
        if "load" in task_lower or "read" in task_lower:
            tags.append("data_loading")
        
        return tags or ["preprocessing"]  # Default
    
    # ========================================================================
    # Execution Recording & Skill Extraction
    # ========================================================================
    
    def record_execution(
        self,
        agent: Literal["Planner", "Executor", "Evaluator", "Reflector"],
        code: str,
        output: str,
        success: bool,
        step_idx: Optional[int] = None,
        step_description: str = "",
        extract_skill: bool = True,
    ):
        """
        Record an execution to the blackboard and optionally extract a skill.
        
        This is the main interface for agents to update memory after executing code.
        
        Args:
            agent: Which agent executed the code
            code: The executed Python code
            output: Execution output
            success: Whether execution succeeded
            step_idx: Associated step index
            step_description: Description of what the step does
            extract_skill: Whether to attempt skill extraction
        """
        # 1. Add to blackboard trace
        trace = TraceEntry(
            timestamp=datetime.now().isoformat(),
            agent=agent,
            action_type="execute",
            code=code,
            output=output[:500] if output else None,  # Truncate for storage
            success=success,
            step_idx=step_idx,
        )
        self._blackboard.add_trace(trace)
        
        # 1.5 Also persist trace to storage
        self._persistence.append_trace(trace.to_dict())
        
        # 2. Extract skill if successful (Knowledge Distillation)
        if extract_skill and success:
            skill = self._skill_library.extract_from_trace(
                code=code,
                success=success,
                step_description=step_description,
            )
            if skill:
                print(f"[MemoryManager] Extracted skill: {skill.name}")
                # Track for PPR co-occurrence recording at end of run
                self._current_run_skill_ids.append(skill.skill_id)
        elif extract_skill and not success and code:
            # Penalize existing skill if the same code was reused but failed
            skill_id = self._skill_library._generate_id(code)
            existing = self._skill_library.get_skill(skill_id)
            if existing:
                existing.reinforce(success=False)
                print(f"[MemoryManager] Penalized skill: {existing.name} (execution failed)")
        
        # 3. Track accessed knowledge nodes for Hebbian update
        if step_description:
            # Infer related concepts from description
            concepts = self._infer_concepts(step_description)
            self._session_accessed_nodes.extend(concepts)
    
    def _infer_concepts(self, description: str) -> List[str]:
        """Infer knowledge graph concepts from a description."""
        concepts = []
        desc_lower = description.lower()
        
        concept_keywords = {
            "concept:qc": ["qc", "quality control", "filter"],
            "concept:normalization": ["normalize", "scale", "log"],
            "concept:hvg": ["hvg", "highly variable", "variable genes"],
            "concept:clustering": ["cluster", "leiden", "louvain"],
            "concept:spatial": ["spatial", "coordinates", "position"],
            "concept:evaluation": ["evaluat", "metric", "ari", "nmi"],
        }
        
        for concept, keywords in concept_keywords.items():
            if any(kw in desc_lower for kw in keywords):
                concepts.append(concept)
        
        return concepts
    
    # ========================================================================
    # Variable Registration
    # ========================================================================
    
    def register_variable(
        self,
        name: str,
        dtype: str,
        agent: Literal["Planner", "Executor", "Evaluator", "Reflector", "User"],
        description: str = "",
        is_artifact: bool = False,
    ):
        """
        Register a variable in the blackboard.
        
        Args:
            name: Variable name (must match Jupyter namespace)
            dtype: Type description
            agent: Which agent created it
            description: Human-readable description
            is_artifact: Whether to persist as artifact
        """
        self._blackboard.register_var(
            name=name,
            dtype=dtype,
            created_by=agent,
            description=description,
            is_artifact=is_artifact,
        )
    
    # ========================================================================
    # Knowledge Graph Operations
    # ========================================================================
    
    def learn_schema_from_reference(
        self,
        adata_path: str,
        schema_name: str,
        description: str = "",
    ) -> DataSchema:
        """
        Learn data schema from a reference AnnData file.
        
        This is called when the agent needs to understand the expected
        data structure from a reference dataset.
        
        Args:
            adata_path: Path to reference h5ad file
            schema_name: Name for the schema
            description: Description of the data
        
        Returns:
            The inferred DataSchema
        """
        schema = self._knowledge_graph.infer_schema_from_adata(
            adata_path=adata_path,
            schema_name=schema_name,
            description=description,
        )
        
        # Track access for Hebbian learning
        self._session_accessed_nodes.append(schema.schema_id)
        
        return schema
    
    def add_domain_rule(
        self,
        name: str,
        description: str,
        condition: str,
        rule_type: Literal["constraint", "semantic", "processing", "evaluation"],
        action: str = "",
    ) -> DomainRule:
        """
        Add a domain rule to the knowledge graph.
        
        Args:
            name: Rule name
            description: What the rule means
            condition: The rule condition (code or natural language)
            rule_type: Type of rule
            action: What to do when rule applies
        
        Returns:
            The created DomainRule
        """
        rule = self._knowledge_graph.add_rule(
            name=name,
            description=description,
            condition=condition,
            rule_type=rule_type,
            action=action,
        )
        
        # Track access
        self._session_accessed_nodes.append(rule.rule_id)
        
        return rule
    
    # ========================================================================
    # Skill Operations
    # ========================================================================
    
    def get_relevant_skills(
        self,
        tags: List[str] = None,
        query: str = None,
        top_k: int = 5,
    ) -> List[Skill]:
        """
        Retrieve relevant skills from the library.
        
        Args:
            tags: Filter by tags
            query: Search query
            top_k: Maximum results
        
        Returns:
            List of relevant skills
        """
        if query:
            return self._skill_library.search(query, top_k=top_k)
        elif tags:
            return self._skill_library.retrieve_by_tags(tags, top_k=top_k)
        else:
            return self._skill_library.retrieve_top_k(k=top_k)
    
    def reinforce_skill(self, skill_id: str, success: bool):
        """
        Reinforce a skill based on execution result (Hebbian learning).
        
        Args:
            skill_id: The skill to reinforce
            success: Whether it succeeded
        """
        self._skill_library.reinforce(skill_id, success)
    
    # ========================================================================
    # Cross-Agent Communication
    # ========================================================================
    
    def send_feedback(self, feedback: Dict[str, Any]):
        """Send feedback for Planner to consume."""
        self._blackboard.set_pending_feedback(feedback)
    
    def receive_feedback(self) -> Optional[Dict[str, Any]]:
        """Receive pending feedback (Planner calls this)."""
        return self._blackboard.consume_pending_feedback()
    
    def send_evaluation(self, metrics: Dict[str, Any]):
        """Send evaluation results for Reflector."""
        self._blackboard.set_pending_evaluation(metrics)
    
    def receive_evaluation(self) -> Optional[Dict[str, Any]]:
        """Receive evaluation results (Reflector calls this)."""
        return self._blackboard.consume_pending_evaluation()
    
    # ========================================================================
    # Round Metrics Tracking (Performance-Aware Reflection)
    # ========================================================================
    
    def record_round_metrics(
        self,
        round_id: int,
        metrics: Dict[str, Any],
        reflection_hint: Optional[str] = None,
    ):
        """
        Record performance metrics for a round after execution/evaluation.
        
        This enables performance comparison across rounds to determine
        whether reflection suggestions led to improvements.
        
        Args:
            round_id: Current round number (1-indexed)
            metrics: Dictionary of metrics (e.g., {"ari": 0.42, "nmi": 0.55})
            reflection_hint: The reflection suggestion applied in this round (if any)
        """
        entry = {
            "round_id": round_id,
            "metrics": metrics.copy() if metrics else {},
            "reflection_hint": reflection_hint,
            "timestamp": datetime.now().isoformat(),
        }
        self._round_metrics.append(entry)
        self._current_reflection_hint = reflection_hint
        
        print(f"[MemoryManager] Round {round_id} metrics: {metrics}")
    
    def get_performance_history(self) -> List[Dict[str, Any]]:
        """Get all round metrics for performance comparison."""
        return self._round_metrics.copy()
    
    def was_performance_improved(
        self,
        metric_key: str = "ari",
        threshold: float = 0.0,
    ) -> Tuple[bool, float]:
        """
        Compare the last two rounds to check if performance improved.
        
        Args:
            metric_key: Which metric to compare (default: "ari")
            threshold: Minimum improvement required (default: 0.0 = any improvement)
        
        Returns:
            Tuple of (improved: bool, delta: float)
        """
        if len(self._round_metrics) < 2:
            return True, 0.0  # First round, assume improved
        
        prev_round = self._round_metrics[-2]
        curr_round = self._round_metrics[-1]
        
        prev_val = prev_round.get("metrics", {}).get(metric_key)
        curr_val = curr_round.get("metrics", {}).get(metric_key)
        
        if prev_val is None or curr_val is None:
            print(f"[MemoryManager] Warning: Missing {metric_key} in metrics history")
            return True, 0.0
        
        delta = float(curr_val) - float(prev_val)
        improved = delta > threshold
        
        status = "improved" if improved else "decreased"
        print(f"[MemoryManager] Performance {status}: {metric_key} {prev_val:.4f} -> {curr_val:.4f} (Δ={delta:+.4f})")
        
        return improved, delta
    
    def get_last_reflection_hint(self) -> Optional[str]:
        """Get the reflection hint from the previous round (if any)."""
        if len(self._round_metrics) < 1:
            return None
        return self._round_metrics[-1].get("reflection_hint")
    
    def get_performance_delta(self, metric_key: str = "ari") -> float:
        """
        Get the performance delta between last two rounds.
        
        Returns 0.0 if there's not enough history.
        """
        _, delta = self.was_performance_improved(metric_key)
        return delta
    
    def update_run_performance(self, current_metric_value: float, metric: str = "ari"):
        """
        Update reliability_score for skills extracted since the last evaluate call.
        Delta = current_metric_value - run_best_metric (historical best within this run).
        Must be called BEFORE consolidate() which clears _current_run_skill_ids.
        """
        new_skill_ids = self._current_run_skill_ids[self._eval_snapshot_idx:]
        if new_skill_ids:
            delta = current_metric_value - self._run_best_metric
            self._skill_library.update_run_performance(new_skill_ids, delta, metric)
            print(f"[MemoryManager] Updated {len(new_skill_ids)} skills with performance_delta={delta:+.4f} (current={current_metric_value:.4f}, best={self._run_best_metric:.4f})")
        # Update snapshot and best metric
        self._eval_snapshot_idx = len(self._current_run_skill_ids)
        if current_metric_value > self._run_best_metric:
            self._run_best_metric = current_metric_value

    # ========================================================================
    # Memory Evolution (Consolidation, Forgetting, Plasticity)
    # ========================================================================

    def consolidate(self, persist: bool = True):
        """
        Perform memory consolidation (State Consolidation).
        
        This should be called periodically or at the end of a task to:
        1. Compress blackboard traces
        2. Update Hebbian weights in knowledge graph
        3. Prune unreliable skills
        4. Persist long-term memory to storage
        
        Args:
            persist: Whether to persist to storage (default: True)
        """
        print("[MemoryManager] Running memory consolidation...")
        
        # 1. Blackboard trace consolidation (automatic in add_trace)
        # Force consolidation if needed
        self._blackboard._consolidate_traces()
        
        # 2. Record PPR co-occurrence from this run, then reset
        if self._current_run_skill_ids:
            self._skill_library.record_cooccurrence(self._current_run_skill_ids)
            self._current_run_skill_ids.clear()
        self._skill_library._run_new_skill_ids.clear()  # Reset run tracking
        self._eval_snapshot_idx = 0
        self._run_best_metric = 0.0

        # 3. Apply Hebbian updates to knowledge graph
        if self._session_accessed_nodes:
            self._knowledge_graph.hebbian_update(self._session_accessed_nodes)
            self._session_accessed_nodes.clear()
        
        # 4. Prune weak edges and unreliable skills
        self._knowledge_graph.prune_weak_edges()
        self._skill_library.prune_unreliable()

        # 5. Persist to storage
        if persist:
            self._persist_long_term_memory()
        
        print("[MemoryManager] Consolidation complete")
    
    def _persist_long_term_memory(self):
        """Persist skill library and knowledge graph to storage."""
        try:
            # Save skills
            skills_data = {
                "skills": {sid: s.to_dict() for sid, s in self._skill_library._skills.items()},
                "ppr_graph": self._skill_library._ppr_graph.to_dict(),
            }
            self._persistence.save_skills(skills_data)
            
            # Save knowledge graph
            kg_data = {
                "schemas": {sid: s.to_dict() for sid, s in self._knowledge_graph._schemas.items()},
                "rules": {rid: r.to_dict() for rid, r in self._knowledge_graph._rules.items()},
                "edges": [e.to_dict() for e in self._knowledge_graph._edges],
            }
            self._persistence.save_knowledge_graph(kg_data)
            
            # Save blackboard state for this session
            self._persistence.save_blackboard(
                self._session.session_id,
                self._blackboard._state_dict
            )
            
            print(f"[MemoryManager] Persisted memory to storage")
        except Exception as e:
            print(f"[MemoryManager] Warning: Failed to persist memory: {e}")
    
    def finalize(self, status: Literal["completed", "failed"] = "completed"):
        """
        Finalize the memory session.

        Called at the end of run_once() to ensure all memory is persisted.

        Args:
            status: Final status of the session (default: "completed")
        """
        if status == "failed":
            self._skill_library.rollback_new_skills()
        self.consolidate(persist=True)
        
        # End the session
        self._persistence.end_session(status)
        
        print(f"[MemoryManager] Session finalized with status: {status}")
    
    # ========================================================================
    # Statistics & Debugging
    # ========================================================================
    
    def stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        return {
            "blackboard": {
                "var_slots": len(self._blackboard._state.var_slots),
                "trace_entries": len(self._blackboard._state.trace_entries),
            },
            "skill_library": {
                "total_skills": len(self._skill_library),
            },
            "knowledge_graph": self._knowledge_graph.stats(),
        }
    
    def __repr__(self) -> str:
        stats = self.stats()
        return (
            f"MemoryManager("
            f"vars={stats['blackboard']['var_slots']}, "
            f"traces={stats['blackboard']['trace_entries']}, "
            f"skills={stats['skill_library']['total_skills']}, "
            f"schemas={stats['knowledge_graph']['num_schemas']})"
        )


# ============================================================================
# Convenience Functions
# ============================================================================

def init_memory(user_task: str, workspace_path: str = ".") -> MemoryManager:
    """Initialize memory for a new task."""
    return MemoryManager.initialize(user_task, workspace_path)


def get_memory() -> Optional[MemoryManager]:
    """Get the current memory manager instance."""
    return MemoryManager.get_instance()
