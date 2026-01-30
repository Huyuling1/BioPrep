"""
Run Logger - 用于记录多智能体系统的运行日志

这个模块提供了一个集中式的日志记录器，用于保存orchestrator、planner、executor、evaluator、reflector
等智能体的输出到本地文件。

日志文件存放在 logs/run_logs 目录下，命名格式为 run_log_YYYYMMDD_HHMM.txt
"""

from __future__ import annotations

import os
import datetime
import json
from typing import Any, Dict, List, Optional, Union
from pathlib import Path


class RunLogger:
    """多智能体运行日志记录器"""
    
    def __init__(self, log_dir: Optional[str] = None, log_name: Optional[str] = None):
        """
        初始化日志记录器
        
        Args:
            log_dir: 日志目录路径。如果为None，默认使用 logs/run_logs
            log_name: 日志文件名。如果为None，自动生成为 run_log_YYYYMMDD_HHMM.txt
        """
        if log_dir is None:
            # 获取项目根目录 (biomni/run_logger.py -> biomni -> project_root)
            project_root = Path(__file__).parent.parent
            log_dir = project_root / "logs" / "run_logs"
        
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        if log_name is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
            log_name = f"run_log_{timestamp}.txt"
        
        self.log_path = self.log_dir / log_name
        self._initialized = False
        
    def _ensure_initialized(self):
        """确保日志文件已初始化"""
        if not self._initialized:
            with open(self.log_path, "w", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write(f"Multi-Agent Run Log\n")
                f.write(f"Started at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 80 + "\n\n")
            self._initialized = True
    
    def log(self, agent: str, event: str, content: Any, level: str = "INFO"):
        """
        记录日志
        
        Args:
            agent: 智能体名称 (Orchestrator, Planner, Executor, Evaluator, Reflector)
            event: 事件名称
            content: 日志内容（可以是字符串、字典或列表）
            level: 日志级别 (INFO, DEBUG, WARNING, ERROR)
        """
        self._ensure_initialized()
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 格式化内容
        if isinstance(content, (dict, list)):
            try:
                content_str = json.dumps(content, indent=2, ensure_ascii=False, default=str)
            except:
                content_str = str(content)
        else:
            content_str = str(content)
        
        log_entry = f"\n[{timestamp}] [{level}] [{agent}] {event}\n"
        log_entry += "-" * 60 + "\n"
        log_entry += content_str + "\n"
        log_entry += "-" * 60 + "\n"
        
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(log_entry)
    
    def log_orchestrator(self, event: str, content: Any, level: str = "INFO"):
        """记录Orchestrator日志"""
        self.log("Orchestrator", event, content, level)
    
    def log_planner(self, event: str, content: Any, level: str = "INFO"):
        """记录Planner日志"""
        self.log("Planner", event, content, level)
    
    def log_executor(self, event: str, content: Any, level: str = "INFO"):
        """记录Executor日志"""
        self.log("Executor", event, content, level)
    
    def log_evaluator(self, event: str, content: Any, level: str = "INFO"):
        """记录Evaluator日志"""
        self.log("Evaluator", event, content, level)
    
    def log_reflector(self, event: str, content: Any, level: str = "INFO"):
        """记录Reflector日志"""
        self.log("Reflector", event, content, level)
    
    def log_step_execution(self, step_idx: int, step_desc: str, kind: str, 
                           agent: str, feedback: Optional[Dict] = None):
        """
        记录步骤执行信息
        
        Args:
            step_idx: 步骤索引
            step_desc: 步骤描述
            kind: 步骤类型 (preprocess, evaluate, other)
            agent: 执行的智能体
            feedback: 执行反馈
        """
        content = {
            "step_idx": step_idx,
            "step_description": step_desc,
            "kind": kind,
            "agent": agent,
            "feedback": feedback
        }
        self.log(agent, f"Step {step_idx + 1} Execution", content)
    
    def log_plan(self, steps: List[Dict], plan_status: str, next_step_idx: int):
        """
        记录计划信息
        
        Args:
            steps: 计划步骤列表
            plan_status: 计划状态
            next_step_idx: 下一步索引
        """
        content = {
            "plan_status": plan_status,
            "next_step_idx": next_step_idx,
            "steps": steps
        }
        self.log_planner("Plan Update", content)
    
    def log_reflection(self, reflector_state: Dict):
        """
        记录反思结果
        
        Args:
            reflector_state: Reflector状态字典
        """
        content = {
            "global_status": reflector_state.get("global_status"),
            "reflection_summary": reflector_state.get("reflection_summary"),
            "improvement_suggestions": reflector_state.get("improvement_suggestions"),
            "replan_decision": reflector_state.get("replan_decision")
        }
        self.log_reflector("Reflection Result", content)
    
    def log_final_result(self, plan_status: str, metrics: Dict, artifacts: List):
        """
        记录最终结果
        
        Args:
            plan_status: 最终计划状态
            metrics: 指标字典
            artifacts: 产物列表
        """
        content = {
            "plan_status": plan_status,
            "metrics": metrics,
            "artifacts": artifacts
        }
        self.log_orchestrator("Final Result", content)
    
    def log_error(self, agent: str, error: Exception, context: str = ""):
        """
        记录错误
        
        Args:
            agent: 发生错误的智能体
            error: 异常对象
            context: 错误上下文
        """
        import traceback
        content = {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "context": context,
            "traceback": traceback.format_exc()
        }
        self.log(agent, "Error", content, level="ERROR")
    
    def log_state(self, agent: str, state: Dict, event: str = "State"):
        """
        记录智能体状态
        
        Args:
            agent: 智能体名称
            state: 状态字典
            event: 事件名称
        """
        # 过滤掉过大的字段
        filtered_state = {}
        for key, value in state.items():
            if key in ("scratchpad", "planner_scratchpad", "executor_scratchpad", "evaluator_scratchpad"):
                # 对于scratchpad，只记录长度
                filtered_state[key] = f"<{len(value)} messages>" if isinstance(value, list) else str(type(value))
            elif isinstance(value, str) and len(value) > 2000:
                filtered_state[key] = value[:2000] + "...[truncated]"
            else:
                filtered_state[key] = value
        
        self.log(agent, event, filtered_state)
    
    def finalize(self):
        """结束日志记录"""
        self._ensure_initialized()
        
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write(f"Run completed at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n")
        
        print(f"[RunLogger] Log saved to: {self.log_path}")


# 全局日志记录器实例
_run_logger: Optional[RunLogger] = None


def get_run_logger() -> Optional[RunLogger]:
    """获取全局日志记录器实例"""
    return _run_logger


def init_run_logger(log_dir: Optional[str] = None, log_name: Optional[str] = None) -> RunLogger:
    """
    初始化全局日志记录器
    
    Args:
        log_dir: 日志目录路径
        log_name: 日志文件名
    
    Returns:
        RunLogger实例
    """
    global _run_logger
    _run_logger = RunLogger(log_dir=log_dir, log_name=log_name)
    return _run_logger


def finalize_run_logger():
    """结束并清理全局日志记录器"""
    global _run_logger
    if _run_logger is not None:
        _run_logger.finalize()
        _run_logger = None
