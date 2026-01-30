# biomni/memory/knowledge_graph.py
"""
Long-term / Factual Memory: Knowledge Graph.

The Knowledge Graph stores:
1. Data Schemas: Structure of AnnData objects (obs, var, obsm keys)
2. Domain Rules: Preprocessing constraints and semantic rules
3. Graph Edges: Relationships between concepts with Hebbian weights

This implements "Graph Plasticity" from idea.md.
"""

from __future__ import annotations
import os
import json
from typing import Any, Dict, List, Optional, Set, Literal
from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class DataSchema:
    """Schema for a data structure (e.g., AnnData)."""
    schema_id: str
    name: str
    description: str = ""
    obs_keys: List[str] = field(default_factory=list)
    var_keys: List[str] = field(default_factory=list)
    obsm_keys: List[str] = field(default_factory=list)
    uns_keys: List[str] = field(default_factory=list)
    layers: List[str] = field(default_factory=list)
    shape: Optional[tuple] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DataSchema":
        return cls(**data)
    
    def to_prompt_context(self) -> str:
        """Generate context string for prompts."""
        lines = [f"### Schema: {self.name}"]
        if self.description:
            lines.append(f"Description: {self.description}")
        if self.obs_keys:
            lines.append(f"obs columns: {', '.join(self.obs_keys[:10])}")
        if self.var_keys:
            lines.append(f"var columns: {', '.join(self.var_keys[:10])}")
        if self.obsm_keys:
            lines.append(f"obsm keys: {', '.join(self.obsm_keys)}")
        if self.shape:
            lines.append(f"Shape: {self.shape}")
        return "\n".join(lines)


@dataclass
class DomainRule:
    """A domain rule or constraint."""
    rule_id: str
    name: str
    description: str
    condition: str  # Natural language or code condition
    action: str = ""  # What to do when condition is met
    rule_type: Literal["constraint", "semantic", "processing", "evaluation"] = "semantic"
    priority: int = 0  # Higher = more important
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DomainRule":
        return cls(**data)


@dataclass
class GraphEdge:
    """An edge in the knowledge graph with Hebbian weight."""
    source: str  # Node ID
    target: str  # Node ID
    relation: str  # Edge type
    hebbian_link: float = 1.0  # Hebbian weight
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GraphEdge":
        return cls(**data)


class KnowledgeGraph:
    """
    Knowledge Graph for factual memory with Graph Plasticity.
    
    Features:
    - Schema storage and inference
    - Domain rules management
    - Hebbian-weighted edges
    - Graph plasticity (edge creation/pruning)
    
    Usage:
        kg = KnowledgeGraph()
        
        # Learn from reference data
        schema = kg.infer_schema_from_adata("ref.h5ad", "stagate_schema")
        
        # Add rules
        kg.add_rule("ari_threshold", "ARI must be > 0.6", ...)
        
        # Hebbian update
        kg.hebbian_update(["concept:qc", "concept:normalization"])
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        self._schemas: Dict[str, DataSchema] = {}
        self._rules: Dict[str, DomainRule] = {}
        self._edges: List[GraphEdge] = []
        self._adjacency: Dict[str, List[str]] = {}
        self._storage_path = storage_path
        
        if storage_path and os.path.exists(storage_path):
            self._load_from_file()
    
    def _load_from_file(self):
        """Load knowledge graph from JSON file."""
        try:
            with open(self._storage_path, "r") as f:
                data = json.load(f)
            
            for sid, sdata in data.get("schemas", {}).items():
                self._schemas[sid] = DataSchema.from_dict(sdata)
            
            for rid, rdata in data.get("rules", {}).items():
                self._rules[rid] = DomainRule.from_dict(rdata)
            
            for edata in data.get("edges", []):
                self._edges.append(GraphEdge.from_dict(edata))
            
            self._rebuild_adjacency()
        except Exception as e:
            print(f"[KnowledgeGraph] Warning: Failed to load: {e}")
    
    def _save_to_file(self):
        """Save knowledge graph to JSON file."""
        if not self._storage_path:
            return
        try:
            data = {
                "schemas": {sid: s.to_dict() for sid, s in self._schemas.items()},
                "rules": {rid: r.to_dict() for rid, r in self._rules.items()},
                "edges": [e.to_dict() for e in self._edges],
            }
            with open(self._storage_path, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[KnowledgeGraph] Warning: Failed to save: {e}")
    
    def _rebuild_adjacency(self):
        """Rebuild adjacency list from edges."""
        self._adjacency = {}
        for edge in self._edges:
            if edge.source not in self._adjacency:
                self._adjacency[edge.source] = []
            self._adjacency[edge.source].append(edge.target)
    
    # ========================================================================
    # Schema Operations
    # ========================================================================
    
    def add_schema(self, schema: DataSchema) -> DataSchema:
        """Add a schema to the knowledge graph."""
        self._schemas[schema.schema_id] = schema
        self._save_to_file()
        return schema
    
    def get_schema(self, schema_id: str) -> Optional[DataSchema]:
        """Get a schema by ID."""
        return self._schemas.get(schema_id)
    
    def infer_schema_from_adata(
        self,
        adata_path: str,
        schema_name: str,
        description: str = "",
    ) -> DataSchema:
        """
        Infer schema from an AnnData file.
        
        This reads the h5ad file and extracts structure information.
        """
        try:
            import scanpy as sc
            adata = sc.read_h5ad(adata_path)
            
            schema = DataSchema(
                schema_id=f"schema_{schema_name}",
                name=schema_name,
                description=description or f"Schema inferred from {adata_path}",
                obs_keys=list(adata.obs.columns),
                var_keys=list(adata.var.columns),
                obsm_keys=list(adata.obsm.keys()) if adata.obsm else [],
                uns_keys=list(adata.uns.keys()) if adata.uns else [],
                layers=list(adata.layers.keys()) if adata.layers else [],
                shape=(adata.n_obs, adata.n_vars),
            )
            
            return self.add_schema(schema)
        except Exception as e:
            print(f"[KnowledgeGraph] Warning: Failed to infer schema: {e}")
            # Return a minimal schema
            return DataSchema(
                schema_id=f"schema_{schema_name}",
                name=schema_name,
                description=f"Placeholder schema (failed to read: {e})",
            )
    
    # ========================================================================
    # Rule Operations
    # ========================================================================
    
    def add_rule(
        self,
        name: str,
        description: str,
        condition: str,
        rule_type: Literal["constraint", "semantic", "processing", "evaluation"] = "semantic",
        action: str = "",
        priority: int = 0,
    ) -> DomainRule:
        """Add a domain rule."""
        rule_id = f"rule_{name.lower().replace(' ', '_')}"
        
        rule = DomainRule(
            rule_id=rule_id,
            name=name,
            description=description,
            condition=condition,
            action=action,
            rule_type=rule_type,
            priority=priority,
        )
        
        self._rules[rule_id] = rule
        self._save_to_file()
        return rule
    
    def get_rules_by_type(
        self,
        rule_type: Literal["constraint", "semantic", "processing", "evaluation"],
    ) -> List[DomainRule]:
        """Get rules by type."""
        return [r for r in self._rules.values() if r.rule_type == rule_type]
    
    # ========================================================================
    # Graph Operations (Plasticity)
    # ========================================================================
    
    def add_edge(
        self,
        source: str,
        target: str,
        relation: str = "related_to",
        weight: float = 1.0,
    ) -> GraphEdge:
        """Add an edge to the graph."""
        edge = GraphEdge(
            source=source,
            target=target,
            relation=relation,
            hebbian_link=weight,
        )
        self._edges.append(edge)
        
        if source not in self._adjacency:
            self._adjacency[source] = []
        self._adjacency[source].append(target)
        
        self._save_to_file()
        return edge
    
    def get_neighbors(self, node: str) -> List[str]:
        """Get neighbors of a node."""
        return self._adjacency.get(node, [])
    
    def hebbian_update(
        self,
        accessed_nodes: List[str],
        learning_rate: float = 0.1,
    ):
        """
        Apply Hebbian update to edges between co-accessed nodes.
        
        Implements: "火一起发的神经元连在一起"
        """
        accessed_set = set(accessed_nodes)
        
        # Update existing edges
        for edge in self._edges:
            if edge.source in accessed_set and edge.target in accessed_set:
                edge.hebbian_link += learning_rate
        
        # Create new edges between co-accessed nodes (sparse)
        for i, node1 in enumerate(accessed_nodes):
            for node2 in accessed_nodes[i+1:]:
                existing = any(
                    (e.source == node1 and e.target == node2) or
                    (e.source == node2 and e.target == node1)
                    for e in self._edges
                )
                if not existing:
                    self.add_edge(node1, node2, "co_accessed", weight=learning_rate)
        
        self._save_to_file()
    
    def prune_weak_edges(self, threshold: float = 0.1):
        """Remove edges with very low Hebbian weight."""
        original_count = len(self._edges)
        self._edges = [e for e in self._edges if e.hebbian_link >= threshold]
        
        if len(self._edges) < original_count:
            self._rebuild_adjacency()
            self._save_to_file()
            print(f"[KnowledgeGraph] Pruned {original_count - len(self._edges)} weak edges")
    
    # ========================================================================
    # Context Generation
    # ========================================================================
    
    def to_prompt_context(self) -> str:
        """Generate context string for agent prompts."""
        lines = []
        
        # Schemas
        if self._schemas:
            lines.append("### Data Schemas:")
            for schema in self._schemas.values():
                lines.append(schema.to_prompt_context())
        
        # Rules
        if self._rules:
            lines.append("\n### Domain Rules:")
            for rule in sorted(self._rules.values(), key=lambda r: -r.priority):
                lines.append(f"- **{rule.name}**: {rule.description}")
                if rule.condition:
                    lines.append(f"  Condition: {rule.condition}")
        
        return "\n".join(lines) if lines else "No knowledge context available."
    
    def get_preprocessing_context(self) -> str:
        """Get context specific to preprocessing tasks."""
        lines = []
        
        # Relevant schemas
        for schema in self._schemas.values():
            lines.append(schema.to_prompt_context())
        
        # Processing rules
        processing_rules = self.get_rules_by_type("processing")
        if processing_rules:
            lines.append("\n### Processing Guidelines:")
            for rule in processing_rules:
                lines.append(f"- {rule.description}")
        
        return "\n".join(lines) if lines else "No preprocessing context."
    
    def stats(self) -> Dict[str, Any]:
        """Get knowledge graph statistics."""
        return {
            "num_schemas": len(self._schemas),
            "num_rules": len(self._rules),
            "num_edges": len(self._edges),
            "num_nodes": len(set(
                [e.source for e in self._edges] + [e.target for e in self._edges]
            )),
        }
