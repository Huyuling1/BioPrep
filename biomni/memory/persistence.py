# biomni/memory/persistence.py
"""
Persistence layer for the memory system.

This module provides:
1. Unified storage backend abstraction
2. Atomic write operations (prevent corruption)
3. Version control for rollback capability
4. Optional SQLite backend for better performance
5. Cross-session state recovery

Storage Hierarchy:
```
.biomni/
├── memory.db              # SQLite database (optional, for performance)
├── skill_library.json     # Skill library (JSON backup)
├── knowledge_graph.json   # Knowledge graph (JSON backup)
├── sessions/              # Session-specific data
│   ├── session_20260104_1234/
│   │   ├── blackboard.json
│   │   ├── trace.jsonl       # Append-only trace log
│   │   └── artifacts/        # Generated files
│   └── ...
└── versions/              # Version history
    ├── skill_library_v001.json
    └── knowledge_graph_v001.json
```
"""

from __future__ import annotations
import os
import json
import shutil
import sqlite3
import hashlib
import threading
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Literal, TypeVar, Generic
from contextlib import contextmanager
from abc import ABC, abstractmethod

T = TypeVar("T")


# ============================================================================
# Storage Backend Abstraction
# ============================================================================

class StorageBackend(ABC):
    """Abstract base class for storage backends."""
    
    @abstractmethod
    def save(self, key: str, data: Dict[str, Any]) -> bool:
        """Save data under a key."""
        pass
    
    @abstractmethod
    def load(self, key: str) -> Optional[Dict[str, Any]]:
        """Load data by key."""
        pass
    
    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        pass
    
    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete data by key."""
        pass
    
    @abstractmethod
    def list_keys(self, prefix: str = "") -> List[str]:
        """List all keys with optional prefix filter."""
        pass


class JSONFileBackend(StorageBackend):
    """
    JSON file-based storage backend.
    
    Features:
    - Atomic writes (write to temp, then rename)
    - Pretty-printed for debugging
    - Version backup on each write
    - Supports nested keys like 'sessions/session_id'
    """
    
    def __init__(self, base_dir: str, max_versions: int = 10):
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._versions_dir = self._base_dir / "versions"
        self._versions_dir.mkdir(exist_ok=True)
        self._max_versions = max_versions
        self._lock = threading.Lock()
    
    def _key_to_path(self, key: str, ensure_parent: bool = False) -> Path:
        """Convert key to file path (supports nested keys like `sessions/<id>`)."""
        # Normalize key and keep directory structure for readability
        normalized = key.strip("/")
        path = (self._base_dir / normalized).with_suffix(".json")
        if ensure_parent:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path
    
    def save(self, key: str, data: Dict[str, Any]) -> bool:
        """
        Save data with atomic write and version backup.
        """
        path = self._key_to_path(key, ensure_parent=True)
        temp_path = path.with_suffix(".json.tmp")
        
        with self._lock:
            try:
                # Write to temp file first
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                
                # Backup existing version
                if path.exists():
                    self._backup_version(key, path)
                
                # Atomic rename
                temp_path.rename(path)
                return True
            except Exception as e:
                print(f"[JSONFileBackend] Error saving {key}: {e}")
                if temp_path.exists():
                    temp_path.unlink()
                return False
    
    def _backup_version(self, key: str, path: Path):
        """Create a version backup."""
        try:
            # Sanitize key for version filename
            safe_key = key.replace("/", "__").replace("\\", "__")
            existing = list(self._versions_dir.glob(f"{safe_key}_v*.json"))
            version = len(existing) + 1
            
            # Copy to versions
            backup_path = self._versions_dir / f"{safe_key}_v{version:03d}.json"
            shutil.copy2(path, backup_path)
            
            # Cleanup old versions
            if len(existing) >= self._max_versions:
                oldest = sorted(existing)[0]
                oldest.unlink()
        except Exception as e:
            print(f"[JSONFileBackend] Warning: Failed to backup version: {e}")
    
    def load(self, key: str) -> Optional[Dict[str, Any]]:
        """Load data from JSON file."""
        path = self._key_to_path(key)
        if not path.exists():
            return None
        
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[JSONFileBackend] Error loading {key}: {e}")
            return None
    
    def exists(self, key: str) -> bool:
        return self._key_to_path(key).exists()
    
    def delete(self, key: str) -> bool:
        path = self._key_to_path(key)
        if path.exists():
            path.unlink()
            return True
        return False
    
    def list_keys(self, prefix: str = "") -> List[str]:
        """List all keys, supporting nested directories."""
        keys: List[str] = []
        for path in self._base_dir.rglob("*.json"):
            # Skip versioned backups directory
            try:
                rel = path.relative_to(self._base_dir)
            except ValueError:
                continue
            if rel.parts and rel.parts[0] == "versions":
                continue
            key = str(rel.with_suffix("")).replace(os.sep, "/")
            if key.startswith(prefix):
                keys.append(key)
        return keys
    
    def get_version_count(self, key: str) -> int:
        """Get number of saved versions for a key."""
        safe_key = key.replace("/", "__").replace("\\", "__")
        return len(list(self._versions_dir.glob(f"{safe_key}_v*.json")))
    
    def restore_version(self, key: str, version: int) -> bool:
        """Restore a specific version."""
        safe_key = key.replace("/", "__").replace("\\", "__")
        backup_path = self._versions_dir / f"{safe_key}_v{version:03d}.json"
        if not backup_path.exists():
            return False
        
        target_path = self._key_to_path(key)
        shutil.copy2(backup_path, target_path)
        return True


class SQLiteBackend(StorageBackend):
    """
    SQLite-based storage backend for better performance with large data.
    
    Features:
    - ACID transactions
    - Better query performance
    - Concurrent access support
    - Automatic schema migration
    """
    
    def __init__(self, db_path: str):
        self._db_path = db_path
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self._local = threading.local()
        self._init_schema()
    
    @property
    def _conn(self) -> sqlite3.Connection:
        """Get thread-local connection."""
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(self._db_path)
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn
    
    def _init_schema(self):
        """Initialize database schema."""
        with self._conn:
            self._conn.executescript("""
                -- Main key-value store
                CREATE TABLE IF NOT EXISTS kv_store (
                    key TEXT PRIMARY KEY,
                    data TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                
                -- Version history
                CREATE TABLE IF NOT EXISTS versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL,
                    data TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(key, version)
                );
                
                -- Skills table (denormalized for faster queries)
                CREATE TABLE IF NOT EXISTS skills (
                    skill_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    code TEXT NOT NULL,
                    description TEXT,
                    tags TEXT,  -- JSON array
                    success_count INTEGER DEFAULT 0,
                    fail_count INTEGER DEFAULT 0,
                    reliability_score REAL,
                    created_at TEXT,
                    last_used_at TEXT
                );
                
                -- Execution traces (append-only log)
                CREATE TABLE IF NOT EXISTS traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    code TEXT,
                    output TEXT,
                    success INTEGER,
                    step_idx INTEGER,
                    metadata TEXT  -- JSON
                );
                
                -- Indexes
                CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session_id);
                CREATE INDEX IF NOT EXISTS idx_skills_tags ON skills(tags);
            """)
    
    def save(self, key: str, data: Dict[str, Any]) -> bool:
        """Save data with automatic versioning."""
        now = datetime.now().isoformat()
        data_json = json.dumps(data, ensure_ascii=False)
        
        try:
            with self._conn:
                # Get current version for backup
                cur = self._conn.execute(
                    "SELECT data FROM kv_store WHERE key = ?", (key,)
                )
                row = cur.fetchone()
                
                if row:
                    # Backup current version
                    cur = self._conn.execute(
                        "SELECT COALESCE(MAX(version), 0) + 1 FROM versions WHERE key = ?",
                        (key,)
                    )
                    next_version = cur.fetchone()[0]
                    self._conn.execute(
                        "INSERT INTO versions (key, data, version, created_at) VALUES (?, ?, ?, ?)",
                        (key, row["data"], next_version, now)
                    )
                    
                    # Update
                    self._conn.execute(
                        "UPDATE kv_store SET data = ?, updated_at = ? WHERE key = ?",
                        (data_json, now, key)
                    )
                else:
                    # Insert
                    self._conn.execute(
                        "INSERT INTO kv_store (key, data, created_at, updated_at) VALUES (?, ?, ?, ?)",
                        (key, data_json, now, now)
                    )
                
                return True
        except Exception as e:
            print(f"[SQLiteBackend] Error saving {key}: {e}")
            return False
    
    def load(self, key: str) -> Optional[Dict[str, Any]]:
        """Load data by key."""
        try:
            cur = self._conn.execute(
                "SELECT data FROM kv_store WHERE key = ?", (key,)
            )
            row = cur.fetchone()
            if row:
                return json.loads(row["data"])
            return None
        except Exception as e:
            print(f"[SQLiteBackend] Error loading {key}: {e}")
            return None
    
    def exists(self, key: str) -> bool:
        cur = self._conn.execute(
            "SELECT 1 FROM kv_store WHERE key = ?", (key,)
        )
        return cur.fetchone() is not None
    
    def delete(self, key: str) -> bool:
        try:
            with self._conn:
                self._conn.execute("DELETE FROM kv_store WHERE key = ?", (key,))
            return True
        except Exception:
            return False
    
    def list_keys(self, prefix: str = "") -> List[str]:
        cur = self._conn.execute(
            "SELECT key FROM kv_store WHERE key LIKE ?",
            (f"{prefix}%",)
        )
        return [row["key"] for row in cur.fetchall()]
    
    # ========================================================================
    # Skill-specific operations (optimized)
    # ========================================================================
    
    def save_skill(self, skill: Dict[str, Any]) -> bool:
        """Save skill to dedicated table for faster queries."""
        try:
            with self._conn:
                self._conn.execute("""
                    INSERT OR REPLACE INTO skills 
                    (skill_id, name, code, description, tags, success_count, 
                     fail_count, reliability_score, created_at, last_used_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    skill["skill_id"],
                    skill["name"],
                    skill["code"],
                    skill.get("description", ""),
                    json.dumps(skill.get("tags", [])),
                    skill.get("success_count", 0),
                    skill.get("fail_count", 0),
                    skill.get("reliability_score", 0.5),
                    skill.get("created_at"),
                    skill.get("last_used_at"),
                ))
            return True
        except Exception as e:
            print(f"[SQLiteBackend] Error saving skill: {e}")
            return False
    
    def get_skills_by_tags(self, tags: List[str], limit: int = 10) -> List[Dict]:
        """Query skills by tags (optimized)."""
        # Build query for any matching tag
        conditions = " OR ".join(["tags LIKE ?" for _ in tags])
        params = [f'%"{tag}"%' for tag in tags]
        
        cur = self._conn.execute(f"""
            SELECT * FROM skills 
            WHERE {conditions}
            ORDER BY reliability_score DESC, success_count DESC
            LIMIT ?
        """, params + [limit])
        
        results = []
        for row in cur.fetchall():
            skill = dict(row)
            skill["tags"] = json.loads(skill["tags"])
            results.append(skill)
        return results
    
    # ========================================================================
    # Trace operations (append-only)
    # ========================================================================
    
    def append_trace(self, session_id: str, trace: Dict[str, Any]) -> bool:
        """Append trace entry (append-only log)."""
        try:
            with self._conn:
                self._conn.execute("""
                    INSERT INTO traces 
                    (session_id, timestamp, agent, action_type, code, output, 
                     success, step_idx, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    session_id,
                    trace.get("timestamp", datetime.now().isoformat()),
                    trace.get("agent", "Unknown"),
                    trace.get("action_type", "unknown"),
                    trace.get("code"),
                    trace.get("output"),
                    1 if trace.get("success", True) else 0,
                    trace.get("step_idx"),
                    json.dumps(trace.get("metadata", {})),
                ))
            return True
        except Exception as e:
            print(f"[SQLiteBackend] Error appending trace: {e}")
            return False
    
    def get_session_traces(self, session_id: str, limit: int = 100) -> List[Dict]:
        """Get traces for a session."""
        cur = self._conn.execute("""
            SELECT * FROM traces 
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (session_id, limit))
        
        results = []
        for row in cur.fetchall():
            trace = dict(row)
            trace["success"] = bool(trace["success"])
            trace["metadata"] = json.loads(trace["metadata"]) if trace["metadata"] else {}
            results.append(trace)
        return list(reversed(results))


# ============================================================================
# Session Manager
# ============================================================================

@dataclass
class SessionInfo:
    """Information about a memory session."""
    session_id: str
    user_task: str
    started_at: str
    ended_at: Optional[str] = None
    status: Literal["active", "completed", "failed"] = "active"
    trace_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionInfo":
        return cls(**data)


class SessionManager:
    """
    Manages memory sessions for cross-task persistence.
    
    Each task execution creates a new session. Sessions are persisted
    and can be resumed or referenced later.
    """
    
    def __init__(self, storage: StorageBackend):
        self._storage = storage
        self._current_session: Optional[SessionInfo] = None
    
    def start_session(self, user_task: str) -> SessionInfo:
        """Start a new session."""
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        session = SessionInfo(
            session_id=session_id,
            user_task=user_task,
            started_at=datetime.now().isoformat(),
        )
        
        self._current_session = session
        self._save_session(session)
        
        print(f"[SessionManager] Started session: {session_id}")
        return session
    
    def end_session(self, status: Literal["completed", "failed"] = "completed"):
        """End the current session."""
        if self._current_session:
            self._current_session.status = status
            self._current_session.ended_at = datetime.now().isoformat()
            self._save_session(self._current_session)
            print(f"[SessionManager] Ended session: {self._current_session.session_id}")
            self._current_session = None
    
    def _save_session(self, session: SessionInfo):
        """Save session info."""
        self._storage.save(f"sessions/{session.session_id}", session.to_dict())
    
    def get_session(self, session_id: str) -> Optional[SessionInfo]:
        """Get a session by ID."""
        data = self._storage.load(f"sessions/{session_id}")
        if data:
            return SessionInfo.from_dict(data)
        return None
    
    def list_sessions(self, limit: int = 20) -> List[SessionInfo]:
        """List recent sessions."""
        keys = self._storage.list_keys("sessions/")
        sessions = []
        for key in sorted(keys, reverse=True)[:limit]:
            data = self._storage.load(key)
            if data:
                sessions.append(SessionInfo.from_dict(data))
        return sessions
    
    @property
    def current_session_id(self) -> Optional[str]:
        if self._current_session:
            return self._current_session.session_id
        return None


# ============================================================================
# Unified Persistence Manager
# ============================================================================

class PersistenceManager:
    """
    Unified persistence manager for the entire memory system.
    
    Provides:
    - Automatic backend selection (SQLite for performance, JSON for portability)
    - Session management
    - Cross-component coordination
    - Export/Import functionality
    
    Usage:
        # Initialize
        pm = PersistenceManager(".biomni")
        
        # Start session
        session = pm.start_session("Preprocess spatial data")
        
        # Save data
        pm.save_skills(skills_dict)
        pm.save_knowledge_graph(kg_dict)
        pm.append_trace(trace_entry)
        
        # End session
        pm.end_session()
        
        # Export for sharing
        pm.export_to_json("export/")
    """
    
    def __init__(
        self,
        base_dir: str = ".biomni",
        use_sqlite: bool = True,
    ):
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize backends
        if use_sqlite:
            db_path = str(self._base_dir / "memory.db")
            self._backend = SQLiteBackend(db_path)
        else:
            self._backend = JSONFileBackend(str(self._base_dir))
        
        # JSON backend always available for export/import
        self._json_backend = JSONFileBackend(str(self._base_dir))
        
        # Session manager
        self._session_manager = SessionManager(self._json_backend)
        
        print(f"[PersistenceManager] Initialized at {self._base_dir}")
    
    # ========================================================================
    # Session Management
    # ========================================================================
    
    def start_session(self, user_task: str) -> SessionInfo:
        """Start a new memory session."""
        return self._session_manager.start_session(user_task)
    
    def end_session(self, status: Literal["completed", "failed"] = "completed"):
        """End the current session."""
        self._session_manager.end_session(status)
    
    @property
    def current_session_id(self) -> Optional[str]:
        return self._session_manager.current_session_id
    
    def list_sessions(self, limit: int = 20) -> List[SessionInfo]:
        return self._session_manager.list_sessions(limit)
    
    # ========================================================================
    # Data Operations
    # ========================================================================
    
    def save(self, key: str, data: Dict[str, Any]) -> bool:
        """Save data under a key."""
        return self._backend.save(key, data)
    
    def load(self, key: str) -> Optional[Dict[str, Any]]:
        """Load data by key."""
        return self._backend.load(key)
    
    def save_skills(self, skills: Dict[str, Any]) -> bool:
        """Save skill library."""
        success = self._backend.save("skill_library", skills)
        # Also save to JSON for portability
        self._json_backend.save("skill_library", skills)
        return success
    
    def load_skills(self) -> Optional[Dict[str, Any]]:
        """Load skill library."""
        return self._backend.load("skill_library")
    
    def save_knowledge_graph(self, kg: Dict[str, Any]) -> bool:
        """Save knowledge graph."""
        success = self._backend.save("knowledge_graph", kg)
        # Also save to JSON for portability
        self._json_backend.save("knowledge_graph", kg)
        return success
    
    def load_knowledge_graph(self) -> Optional[Dict[str, Any]]:
        """Load knowledge graph."""
        return self._backend.load("knowledge_graph")
    
    def save_blackboard(self, session_id: str, state: Dict[str, Any]) -> bool:
        """Save blackboard state for a session."""
        return self._backend.save(f"blackboard/{session_id}", state)
    
    def load_blackboard(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Load blackboard state for a session."""
        return self._backend.load(f"blackboard/{session_id}")
    
    # ========================================================================
    # Trace Operations
    # ========================================================================
    
    def append_trace(self, trace: Dict[str, Any]) -> bool:
        """Append a trace entry to the current session."""
        session_id = self.current_session_id
        if not session_id:
            print("[PersistenceManager] Warning: No active session for trace")
            return False
        
        if isinstance(self._backend, SQLiteBackend):
            return self._backend.append_trace(session_id, trace)
        else:
            # JSON fallback: append to JSONL file
            trace_dir = self._base_dir / "sessions" / session_id
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_file = trace_dir / "trace.jsonl"
            with open(trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(trace, ensure_ascii=False) + "\n")
            return True
    
    def get_session_traces(self, session_id: str, limit: int = 100) -> List[Dict]:
        """Get traces for a session."""
        if isinstance(self._backend, SQLiteBackend):
            return self._backend.get_session_traces(session_id, limit)
        else:
            # JSON fallback
            trace_file = self._base_dir / "sessions" / session_id / "trace.jsonl"
            if not trace_file.exists():
                return []
            traces = []
            with open(trace_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        traces.append(json.loads(line))
            return traces[-limit:]
    
    # ========================================================================
    # Export/Import
    # ========================================================================
    
    def export_to_json(self, export_dir: str):
        """Export all memory to JSON files for sharing/backup."""
        export_path = Path(export_dir)
        export_path.mkdir(parents=True, exist_ok=True)
        
        # Export skills
        skills = self.load_skills()
        if skills:
            with open(export_path / "skill_library.json", "w") as f:
                json.dump(skills, f, indent=2, ensure_ascii=False)
        
        # Export knowledge graph
        kg = self.load_knowledge_graph()
        if kg:
            with open(export_path / "knowledge_graph.json", "w") as f:
                json.dump(kg, f, indent=2, ensure_ascii=False)
        
        print(f"[PersistenceManager] Exported to {export_dir}")
    
    def import_from_json(self, import_dir: str):
        """Import memory from JSON files."""
        import_path = Path(import_dir)
        
        # Import skills
        skill_file = import_path / "skill_library.json"
        if skill_file.exists():
            with open(skill_file, "r") as f:
                self.save_skills(json.load(f))
        
        # Import knowledge graph
        kg_file = import_path / "knowledge_graph.json"
        if kg_file.exists():
            with open(kg_file, "r") as f:
                self.save_knowledge_graph(json.load(f))
        
        print(f"[PersistenceManager] Imported from {import_dir}")
    
    # ========================================================================
    # Maintenance
    # ========================================================================
    
    def vacuum(self):
        """Optimize storage (SQLite vacuum, cleanup old versions)."""
        if isinstance(self._backend, SQLiteBackend):
            self._backend._conn.execute("VACUUM")
            print("[PersistenceManager] SQLite vacuumed")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        stats = {
            "base_dir": str(self._base_dir),
            "backend_type": type(self._backend).__name__,
        }
        
        if isinstance(self._backend, SQLiteBackend):
            cur = self._backend._conn.execute(
                "SELECT COUNT(*) FROM skills"
            )
            stats["skill_count"] = cur.fetchone()[0]
            
            cur = self._backend._conn.execute(
                "SELECT COUNT(*) FROM traces"
            )
            stats["trace_count"] = cur.fetchone()[0]
        
        return stats


# ============================================================================
# Global Instance
# ============================================================================

_persistence_manager: Optional[PersistenceManager] = None


def get_persistence_manager(base_dir: str = ".biomni") -> PersistenceManager:
    """Get or create the global persistence manager."""
    global _persistence_manager
    if _persistence_manager is None:
        _persistence_manager = PersistenceManager(base_dir)
    return _persistence_manager


def reset_persistence_manager():
    """Reset the global persistence manager."""
    global _persistence_manager
    _persistence_manager = None
