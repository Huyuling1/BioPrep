import glob
import inspect
import os
import json, re
from collections.abc import Generator
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypedDict, Optional, Tuple, Dict

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from biomni.config import default_config
from biomni.llm import SourceType, get_llm
from biomni.model.retriever import ToolRetriever
from biomni.tool.support_tools import run_python_repl
from biomni.tool.tool_registry import ToolRegistry

from biomni.agent.a1 import A1

class A1Manager:
    def __init__(
        self,
        agent: Optional[A1] = None,
        agent_init_kwargs: Optional[Dict[str, Any]] = None,
        enable_manager: bool = True,
        ari_threshold: float = 0.6,
        max_retries: int = 3,
        retry_suffix: Optional[str] = None,
        reset_between_retries: bool = True,
    ):
        """
        Args:
            agent: A1 instance; if None, a default A1 agent will be created.
        """
        if agent is None and not agent_init_kwargs:
            raise ValueError("Either agent or agent_init_kwargs must be provided.")
        
        self._agent_init_kwargs = agent_init_kwargs or {}
        self._agent: A1 = agent if agent is not None else A1(**self._agent_init_kwargs)
        
        self.enable_manager = enable_manager
        self.ari_threshold = ari_threshold
        self.max_retries = max_retries
        self.retry_suffix = retry_suffix
        self.reset_between_retries = reset_between_retries
        
    def go(
        self,
        prompt: str,
        use_manager: Optional[bool] = None,
        ari_threshold: Optional[float] = None,
        max_retries: Optional[int] = None,
        retry_suffix: Optional[str] = None,
        reset_between_retries: Optional[bool] = None,
    ) -> Tuple[Any, str]:
        enabled = self.enable_manager if use_manager is None else use_manager
        th = self.ari_threshold if ari_threshold is None else ari_threshold
        limit = self.max_retries if max_retries is None else max_retries
        do_reset = self.reset_between_retries if reset_between_retries is None else reset_between_retries
        suffix = retry_suffix if retry_suffix is not None else (self.retry_suffix or self._default_retry_suffix(th))

        if not enabled:
            # 单轮，完全等价于原 A1 行为
            return self._agent.go(prompt)
        
        # 首轮
        log, text = self._run_once(prompt, do_reset=False)
        ari = self._extract_ari(text)
        tries = 0
        
        # 重试逻辑
        while (ari is None or ari < th) and tries < limit:
            tries += 1
            improved_prompt = f"{prompt}\n{suffix}\n[Retry #{tries}]"
            log , text = self._run_once(improved_prompt, do_reset=do_reset)
            ari = self._extract_ari(text)
            
        return log, text
    
    def _run_once(self, prompt: str, do_reset: bool) -> Tuple[Any, str]:
        if do_reset:
            self._agent = A1(**self._agent_init_kwargs)
        return self._agent.go(prompt)
    
    @staticmethod
    def _default_retry_suffix(th: float) -> str:
        return (
            "\n\n[Manager Instruction] Previous run did not meet the ARI target. "
            "Rerun the full spatial transcriptomics preprocessing + clustering pipeline "
            "more conservatively. Diagnose likely failure modes (over-aggressive QC, "
            "wrong K, spatial graph lost, normalization/HVG mismatch). Adjust parameters "
            f"to achieve ARI ≥ {th}. At the end, print `ARI: <value>` in [0,1]."
        )
        
    @staticmethod
    def _extract_ari(text: str) -> Optional[float]:
        """优先解析 JSON, 其次正则; 自动把 73 或 73% 归一为 0.73。"""
        if not isinstance(text, str) or not text.strip():
            return None

        # --- 1. Try JSON extraction (robust for structured outputs) ---
        try:
            obj = json.loads(text)
            # check nested keys
            for keys in (["metrics", "ari"], ["eval", "ari"], ["ari"]):
                cur = obj
                ok = True
                for k in keys:
                    if isinstance(cur, dict) and k in cur:
                        cur = cur[k]
                    else:
                        ok = False
                        break
                if ok and isinstance(cur, (int, float)):
                    v = float(cur)
                    return v / 100.0 if 1.0 < v <= 100.0 else v
        except Exception:
            pass

        # --- 2. Normalize text (remove markdown bullets, <solution> etc.) ---
        norm_text = text.replace("**", "")
        norm_text = re.sub(r"<\/?solution>", "", norm_text, flags=re.IGNORECASE)
        norm_text = re.sub(r"[\n\r\t]+", " ", norm_text)

        # --- 3. Search for patterns like 'Adjusted Rand Index (ARI): 0.2613' ---
        pat_full = r"Adjusted\s*Rand\s*Index\s*\(.*?ARI.*?\)\s*[:=]\s*(?P<val>\d+(\.\d+)?)"
        m = re.search(pat_full, norm_text, flags=re.IGNORECASE)
        if m:
            try:
                v = float(m.group("val"))
                return v / 100.0 if 1.0 < v <= 100.0 else v
            except Exception:
                pass

        # --- 4. Generic 'ARI: 0.73' or 'ari=73%' ---
        generic_patterns = [
            r"\bARI\s*[:=]\s*(?P<val>\d+(\.\d+)?)\b",
            r"\bari\s*[:=]\s*(?P<val>\d+(\.\d+)?)\b",
        ]
        for pat in generic_patterns:
            m = re.search(pat, norm_text, flags=re.IGNORECASE)
            if not m:
                continue
            gd = m.groupdict()
            try:
                if gd.get("val") is not None:
                    v = float(gd["val"])
                    if 1.0 < v <= 100.0:
                        return v / 100.0
                    if 0.0 <= v <= 1.0:
                        return v
                if gd.get("pct") is not None:
                    p = float(gd["pct"])
                    if 0.0 <= p <= 100.0:
                        return p / 100.0
            except Exception:
                pass

        # --- 5. Fallback: detect numeric after 'ARI' anywhere ---
        m = re.search(r"ARI.*?(\d+\.\d+)", norm_text, flags=re.IGNORECASE)
        if m:
            try:
                v = float(m.group(1))
                return v / 100.0 if 1.0 < v <= 100.0 else v
            except Exception:
                pass
        return None
    

    # --------- Optional: delegate unknown attrs to inner agent ---------
    def __getattr__(self, name: str):
        """
        方便外部继续访问 A1 的属性/工具：
        - 如 self._agent.llm, self._agent.retriever 等。
        """
        return getattr(self._agent, name)