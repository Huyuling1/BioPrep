# biomni/memory/skill_library.py
"""
Long-term / Experiential Memory: Skill Library.

The Skill Library stores reusable code snippets with:
- Hebbian-weighted retrieval (success increases weight)
- Tag-based organization
- Automatic extraction from execution traces

This implements "Knowledge Distillation" from idea.md.
"""

from __future__ import annotations
import os
import re
import json
import hashlib
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict, fields as dataclass_fields
from datetime import datetime


@dataclass
class Skill:
    """A reusable code skill."""
    skill_id: str
    name: str
    code: str
    description: str = ""
    tags: List[str] = field(default_factory=list)
    success_count: int = 0
    fail_count: int = 0
    hebbian_weight: float = 0.5  # Initial neutral weight
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_used_at: Optional[str] = None
    # Performance-aware fields for reflection learning
    performance_delta: float = 0.0  # Δ metric when this skill was used (positive = improvement)
    performance_metric: str = "ari"  # Which metric this delta refers to (e.g., "ari", "nmi")
    associated_reflection: Optional[str] = None  # Reflection hint that led to this skill
    embedding: Optional[List[float]] = field(default=None)  # Cached sentence embedding

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Skill":
        # Filter to known fields for forward/backward schema compatibility
        valid = {f.name for f in dataclass_fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})
    
    @property
    def reliability(self) -> float:
        """Calculate reliability score (0-1)."""
        total = self.success_count + self.fail_count
        if total == 0:
            return 0.5
        return self.success_count / total
    
    def reinforce(self, success: bool, learning_rate: float = 0.1):
        """
        Update Hebbian weight based on execution result.
        
        Implements simplified Hebbian learning:
        - Success: weight += lr * (1 - weight)
        - Failure: weight -= lr * weight
        """
        if success:
            self.success_count += 1
            self.hebbian_weight += learning_rate * (1.0 - self.hebbian_weight)
        else:
            self.fail_count += 1
            self.hebbian_weight -= learning_rate * self.hebbian_weight
        
        # Clamp to [0.1, 0.95]
        self.hebbian_weight = max(0.1, min(0.95, self.hebbian_weight))
        self.last_used_at = datetime.now().isoformat()


class EmbeddingRetriever:
    """
    Lazy-loading sentence-transformer wrapper for skill embedding retrieval.
    Uses cosine similarity (vectors are L2-normalised before storage).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None  # Loaded on first use

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self._model_name)
                print(f"[EmbeddingRetriever] Loaded model '{self._model_name}'")
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for embedding retrieval. "
                    "Install it with: pip install sentence-transformers"
                )
        return self._model

    def encode(self, texts: List[str]):
        """Encode texts to L2-normalised numpy embeddings (N, D)."""
        import numpy as np
        model = self._load_model()
        return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def is_available(self) -> bool:
        """Return True if sentence-transformers is importable."""
        try:
            import sentence_transformers  # noqa: F401
            return True
        except ImportError:
            return False


class PPRSkillGraph:
    """
    Directed co-occurrence graph over skills with Personalized PageRank retrieval.

    Edges are created when two skills are successfully used in the same task run
    (within a sliding window of size 2), weighted by co-occurrence count.
    PPR is seeded on embedding-matched skills to surface related skill chains.
    """

    def __init__(self):
        self._edges: Dict[Tuple[str, str], float] = {}  # (from_id, to_id) -> weight
        self._graph = None  # networkx.DiGraph, rebuilt lazily

    # ------------------------------------------------------------------ #
    # Graph mutations                                                       #
    # ------------------------------------------------------------------ #

    def add_cooccurrence(self, from_id: str, to_id: str, weight: float = 1.0):
        """Increment edge weight between two skill IDs."""
        key = (from_id, to_id)
        self._edges[key] = self._edges.get(key, 0.0) + weight
        self._graph = None  # Invalidate cached graph

    def record_run_sequence(self, skill_ids: List[str]):
        """
        Record co-occurrences from an ordered list of skills used in one run.
        Uses a window of 2: skill[i] → skill[i+1] and skill[i] → skill[i+2].
        """
        for i, sid in enumerate(skill_ids):
            for j in range(i + 1, min(i + 3, len(skill_ids))):
                self.add_cooccurrence(sid, skill_ids[j])

    # ------------------------------------------------------------------ #
    # PPR retrieval                                                         #
    # ------------------------------------------------------------------ #

    def _get_graph(self):
        if self._graph is None:
            import networkx as nx
            G = nx.DiGraph()
            for (u, v), w in self._edges.items():
                G.add_edge(u, v, weight=w)
            self._graph = G
        return self._graph

    def ppr_retrieve(
        self, seed_ids: List[str], top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Run Personalized PageRank seeded on seed_ids.
        Returns top_k (skill_id, score) pairs, excluding seeds themselves.
        """
        G = self._get_graph()
        if G.number_of_nodes() == 0:
            return []

        valid_seeds = [s for s in seed_ids if s in G.nodes()]
        if not valid_seeds:
            return []

        personalization = {n: 0.0 for n in G.nodes()}
        for sid in valid_seeds:
            personalization[sid] = 1.0 / len(valid_seeds)

        import networkx as nx
        scores = nx.pagerank(
            G, personalization=personalization, weight="weight", alpha=0.85
        )
        ranked = sorted(
            [(sid, sc) for sid, sc in scores.items() if sid not in valid_seeds],
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]

    # ------------------------------------------------------------------ #
    # Serialisation                                                         #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> Dict:
        return {
            "edges": [
                {"from": u, "to": v, "weight": w}
                for (u, v), w in self._edges.items()
            ]
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "PPRSkillGraph":
        g = cls()
        for edge in data.get("edges", []):
            g._edges[(edge["from"], edge["to"])] = edge["weight"]
        return g


class SkillLibrary:
    """
    Library of reusable code skills with Hebbian learning.
    
    Features:
    - Tag-based retrieval
    - Hebbian-weighted ranking
    - Automatic skill extraction from traces
    - Pruning of unreliable skills
    
    Usage:
        lib = SkillLibrary()
        
        # Add a skill
        skill = lib.add_skill(name, code, tags=["preprocessing"])
        
        # Retrieve skills
        skills = lib.retrieve_by_tags(["preprocessing"], top_k=5)
        
        # Reinforce after execution
        lib.reinforce(skill_id, success=True)
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        self._skills: Dict[str, Skill] = {}
        self._storage_path = storage_path
        self._embedder = EmbeddingRetriever()
        self._ppr_graph = PPRSkillGraph()

        if storage_path and os.path.exists(storage_path):
            self._load_from_file()
    
    def _load_from_file(self):
        """Load skills and PPR graph from JSON file."""
        try:
            with open(self._storage_path, "r") as f:
                data = json.load(f)
            for sid, sdata in data.get("skills", {}).items():
                self._skills[sid] = Skill.from_dict(sdata)
            if "ppr_graph" in data:
                self._ppr_graph = PPRSkillGraph.from_dict(data["ppr_graph"])
        except Exception as e:
            print(f"[SkillLibrary] Warning: Failed to load skills: {e}")
    
    def _save_to_file(self):
        """Save skills and PPR graph to JSON file."""
        if not self._storage_path:
            return
        try:
            data = {
                "skills": {sid: s.to_dict() for sid, s in self._skills.items()},
                "ppr_graph": self._ppr_graph.to_dict(),
            }
            with open(self._storage_path, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[SkillLibrary] Warning: Failed to save skills: {e}")
    
    def add_skill(
        self,
        name: str,
        code: str,
        description: str = "",
        tags: List[str] = None,
    ) -> Skill:
        """Add a new skill to the library."""
        skill_id = self._generate_id(code)
        
        if skill_id in self._skills:
            # Skill already exists, reinforce instead
            self._skills[skill_id].reinforce(success=True)
            return self._skills[skill_id]
        
        skill = Skill(
            skill_id=skill_id,
            name=name,
            code=code,
            description=description,
            tags=tags or [],
        )
        
        self._skills[skill_id] = skill
        self._save_to_file()
        return skill
    
    def _generate_id(self, code: str) -> str:
        """Generate a unique ID for a skill based on code hash."""
        normalized = re.sub(r"\s+", " ", code.strip())
        return f"skill_{hashlib.md5(normalized.encode()).hexdigest()[:12]}"
    
    def get_skill(self, skill_id: str) -> Optional[Skill]:
        """Get a skill by ID."""
        return self._skills.get(skill_id)
    
    def retrieve_by_tags(self, tags: List[str], top_k: int = 5) -> List[Skill]:
        """Retrieve skills by tags, ranked by Hebbian weight."""
        matching = []
        for skill in self._skills.values():
            if any(tag in skill.tags for tag in tags):
                matching.append(skill)
        
        # Sort by Hebbian weight (descending)
        matching.sort(key=lambda s: s.hebbian_weight, reverse=True)
        return matching[:top_k]
    
    def retrieve_top_k(self, k: int = 5) -> List[Skill]:
        """Retrieve top-k skills by Hebbian weight."""
        skills = list(self._skills.values())
        skills.sort(key=lambda s: s.hebbian_weight, reverse=True)
        return skills[:k]
    
    def search(self, query: str, top_k: int = 5) -> List[Skill]:
        """Search skills by name/description/code."""
        query_lower = query.lower()
        matching = []
        
        for skill in self._skills.values():
            score = 0
            if query_lower in skill.name.lower():
                score += 3
            if query_lower in skill.description.lower():
                score += 2
            if query_lower in skill.code.lower():
                score += 1
            
            if score > 0:
                matching.append((score, skill))
        
        # Sort by score then Hebbian weight
        matching.sort(key=lambda x: (x[0], x[1].hebbian_weight), reverse=True)
        return [s for _, s in matching[:top_k]]
    
    def reinforce(self, skill_id: str, success: bool):
        """Reinforce a skill based on execution result."""
        if skill_id in self._skills:
            self._skills[skill_id].reinforce(success)
            self._save_to_file()
    
    def prune_unreliable(self, threshold: float = 0.2):
        """Remove skills with very low Hebbian weight."""
        to_remove = [
            sid for sid, skill in self._skills.items()
            if skill.hebbian_weight < threshold and skill.success_count + skill.fail_count > 3
        ]
        for sid in to_remove:
            del self._skills[sid]
        
        if to_remove:
            self._save_to_file()
            print(f"[SkillLibrary] Pruned {len(to_remove)} unreliable skills")
    
    def extract_from_trace(
        self,
        code: str,
        success: bool,
        step_description: str = "",
        performance_delta: float = 0.0,
        performance_metric: str = "ari",
        reflection_hint: Optional[str] = None,
    ) -> Optional[Skill]:
        """
        Extract a skill from an execution trace.
        
        Only extracts skills from successful executions with positive performance impact.
        
        Args:
            code: The executed code
            success: Whether execution succeeded
            step_description: Description of what the code does
            performance_delta: Δ metric (positive = improvement). Skills with delta <= 0 are deprioritized.
            performance_metric: Which metric this delta refers to (e.g., "ari", "nmi")
            reflection_hint: The reflection suggestion that led to this skill
        """
        if not success or not code or len(code) < 50:
            return None
        
        # Filter out obvious template/example code that shouldn't be saved
        invalid_patterns = [
            "your_python_code_here",  # Template placeholder
            "your_final_answer",  # Template placeholder
            "Replace [execute]",  # Instruction text
            "REMINDER: Your response",  # Retry hint
        ]
        code_lower = code.lower()
        for pattern in invalid_patterns:
            if pattern.lower() in code_lower:
                print(f"[SkillLibrary] Skipping template/example code: {code[:50]}...")
                return None
        
        # Must have at least one meaningful operation (import, function call, assignment)
        has_import = "import " in code
        has_function_call = bool(re.search(r'\w+\s*\([^)]*\)', code))
        has_assignment = "=" in code and "==" not in code.split("=")[0]
        
        if not (has_import or has_function_call or has_assignment):
            print(f"[SkillLibrary] Skipping trivial code without meaningful operations")
            return None
        
        # Infer tags from code
        tags = self._infer_tags(code)
        
        # Infer name from description or code
        name = self._infer_name(step_description, code)
        
        skill = self.add_skill(
            name=name,
            code=code,
            description=step_description,
            tags=tags,
        )
        
        # Update performance-aware fields
        if skill:
            skill.performance_delta = performance_delta
            skill.performance_metric = performance_metric
            skill.associated_reflection = reflection_hint
            # Boost Hebbian weight if performance improved
            if performance_delta > 0:
                skill.hebbian_weight = min(0.95, skill.hebbian_weight + 0.1 * performance_delta)
            self._save_to_file()
        
        return skill
    
    def _infer_tags(self, code: str) -> List[str]:
        """Infer tags from code content."""
        tags = []
        code_lower = code.lower()
        
        tag_patterns = {
            "data_loading": ["read_h5ad", "read_csv", "load", "open"],
            "preprocessing": ["filter", "normalize", "log1p", "scale"],
            "quality_control": ["filter_cells", "filter_genes", "qc", "pct_counts"],
            "hvg": ["highly_variable", "hvg", "variable_genes"],
            "clustering": ["leiden", "louvain", "cluster", "kmeans"],
            "visualization": ["plot", "umap", "tsne", "scatter"],
            "evaluation": ["ari", "nmi", "silhouette", "metric"],
            "spatial_analysis": ["spatial", "stagate", "neighbors"],
            "io": ["write", "save", "to_csv", "to_h5ad"],
        }
        
        for tag, patterns in tag_patterns.items():
            if any(p in code_lower for p in patterns):
                tags.append(tag)
        
        return tags or ["general"]
    
    def _infer_name(self, description: str, code: str) -> str:
        """Infer skill name from description or code."""
        if description:
            words = description.split()[:5]
            return "_".join(w.lower() for w in words if w.isalnum())
        
        # Extract function calls from code
        func_match = re.search(r"(\w+)\s*\(", code)
        if func_match:
            return f"skill_{func_match.group(1)}"
        
        return f"skill_{datetime.now().strftime('%H%M%S')}"
    
    # ------------------------------------------------------------------ #
    # Embedding-based retrieval                                            #
    # ------------------------------------------------------------------ #

    def _ensure_embeddings(self, skills: List[Skill]):
        """Compute and cache embeddings for any skill that lacks one."""
        to_encode = [s for s in skills if s.embedding is None]
        if not to_encode:
            return
        texts = [
            f"{s.name} {s.description} {s.code[:200]}" for s in to_encode
        ]
        embeddings = self._embedder.encode(texts)
        for skill, emb in zip(to_encode, embeddings):
            skill.embedding = emb.tolist()
        self._save_to_file()

    def retrieve_by_embedding(self, query: str, top_k: int = 5) -> List[Skill]:
        """
        Retrieve skills by cosine similarity to `query`.
        Falls back to tag-based retrieval when embeddings are unavailable.
        Score = 0.7 * cosine_sim + 0.3 * hebbian_weight.
        """
        import numpy as np

        skills = list(self._skills.values())
        if not skills:
            return []

        self._ensure_embeddings(skills)

        valid = [s for s in skills if s.embedding is not None]
        if not valid:
            return self.retrieve_by_tags([], top_k=top_k)

        query_vec = self._embedder.encode([query])[0]          # (D,)
        skill_vecs = np.array([s.embedding for s in valid])    # (N, D)
        sims = skill_vecs @ query_vec                          # cosine sim (normalised)

        hebbian = np.array([s.hebbian_weight for s in valid])
        scores = 0.7 * sims + 0.3 * hebbian

        top_idx = np.argsort(scores)[::-1][:top_k]
        return [valid[i] for i in top_idx]

    def retrieve_by_embedding_with_ppr(
        self, query: str, top_k: int = 5
    ) -> List[Skill]:
        """
        Two-stage retrieval:
          Stage 1 — Embedding similarity to find seed skills.
          Stage 2 — PPR on the co-occurrence graph to surface related skills.
        Returns merged, deduplicated top-k skills.
        """
        seed_k = max(3, top_k // 2)
        seed_skills = self.retrieve_by_embedding(query, top_k=seed_k)
        seed_ids = [s.skill_id for s in seed_skills]

        ppr_results = self._ppr_graph.ppr_retrieve(seed_ids, top_k=top_k)
        ppr_ids = [sid for sid, _ in ppr_results]

        # Merge seeds first, then PPR expansions, dedup, cap at top_k
        seen: Dict[str, Skill] = {}
        for s in seed_skills:
            seen[s.skill_id] = s
        for sid in ppr_ids:
            if sid not in seen and sid in self._skills:
                seen[sid] = self._skills[sid]
            if len(seen) >= top_k:
                break

        return list(seen.values())[:top_k]

    def record_cooccurrence(self, skill_ids: List[str]):
        """
        Record ordered co-occurrence of skills from a completed run.
        Updates the PPR graph and persists to file.
        """
        if len(skill_ids) < 2:
            return
        self._ppr_graph.record_run_sequence(skill_ids)
        self._save_to_file()
        print(f"[SkillLibrary] Recorded co-occurrence for {len(skill_ids)} skills")

    # ------------------------------------------------------------------ #
    # Prompt context generation                                            #
    # ------------------------------------------------------------------ #

    def to_prompt_context(
        self,
        tags: List[str] = None,
        max_skills: int = 5,
        query: str = None,
    ) -> str:
        """
        Generate context string for agent prompts.

        Retrieval priority:
          1. Embedding + PPR  (when `query` is provided and sentence-transformers available)
          2. Tag-based        (fallback or when `query` is None)
          3. Top-K by weight  (final fallback when no tags either)
        """
        if query and self._embedder.is_available():
            skills = self.retrieve_by_embedding_with_ppr(query, top_k=max_skills)
            if not skills:
                skills = self.retrieve_by_tags(tags or [], top_k=max_skills)
        elif tags:
            skills = self.retrieve_by_tags(tags, top_k=max_skills)
        else:
            skills = self.retrieve_top_k(k=max_skills)

        if not skills:
            return "No relevant skills found."

        lines = ["### Available Skills:"]
        for skill in skills:
            reliability = f"{skill.reliability:.0%}"
            lines.append(f"\n#### {skill.name} (reliability: {reliability})")
            lines.append(f"Tags: {', '.join(skill.tags)}")
            lines.append(f"```python\n{skill.code[:500]}\n```")

        return "\n".join(lines)
    
    def __len__(self) -> int:
        return len(self._skills)
