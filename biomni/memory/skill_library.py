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
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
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
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Skill":
        return cls(**data)
    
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
        
        if storage_path and os.path.exists(storage_path):
            self._load_from_file()
    
    def _load_from_file(self):
        """Load skills from JSON file."""
        try:
            with open(self._storage_path, "r") as f:
                data = json.load(f)
            for sid, sdata in data.get("skills", {}).items():
                self._skills[sid] = Skill.from_dict(sdata)
        except Exception as e:
            print(f"[SkillLibrary] Warning: Failed to load skills: {e}")
    
    def _save_to_file(self):
        """Save skills to JSON file."""
        if not self._storage_path:
            return
        try:
            data = {"skills": {sid: s.to_dict() for sid, s in self._skills.items()}}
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
    
    def to_prompt_context(self, tags: List[str] = None, max_skills: int = 5) -> str:
        """Generate context string for agent prompts."""
        if tags:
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
