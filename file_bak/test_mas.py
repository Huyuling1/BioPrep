import json, re, os, datetime
from typing import Any, Dict, List
from langchain_core.messages import HumanMessage, BaseMessage, AIMessage
from file_bak.a1_bak import A1
from biomni.agent.planner.graph_v2 import build_planner_workflow
from biomni.agent.executor.graph import build_executor_workflow
from biomni.helpers.utils import parse_checklist, first_unchecked
from IPython.display import Image, display

def extract_plan_text_from_scratchpad(scratchpad: List[BaseMessage]) -> str:
    """
    在 scratchpad 的 AIMessage 中，从后往前找最后一条包含 '1. [ ]' 这类 checklist 的文本。
    你之前 Planner 里已经有类似 `_latest_plan_text`，这里给一个独立 helper 方便 orchestrator 复用。
    """
    import re

    CHECKLINE = re.compile(r"^\s*\d+\.\s*\[(?: |✓|✗)\]\s*", re.M)

    for m in reversed(scratchpad):
        if isinstance(m, AIMessage):
            txt = str(m.content)
            if CHECKLINE.search(txt):
                return txt
    return ""

def run_planner_executor():
    core_agent = A1(
        path="biomni_data_test/",
        llm="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=0.0,
    )

    planner_app = build_planner_workflow()
    executor_app = build_executor_workflow(core_agent)
    # display(Image(planner_app.get_graph().draw_mermaid_png()))
    # png_data = planner_app.get_graph().draw_mermaid_png()
    # with open("./figs/planner_workflow.png", "wb") as f:
    #     f.write(png_data)
    # print("Graph saved to planner_workflow.png")

    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base_path = "/home/bingxing2/ailab/raojiyong/datasets/SC_data"
    user_query = f"""
    Plan and execute a complete preprocessing workflow for the spatial transcriptomics dataset
    (human dorsolateral prefrontal cortex) at [{base_path}/DLPFC151676.h5ad] for downstream clustering with MAXIMAL data retention.

    Goal:
    - Phase 1: Preprocessing the raw data, and save as DLPFC151676_process_{{current_datetime}}.h5ad
    - Phase 2: Run evaluation on preprocessed data, keep the ari > 0.6

    Using tool for evaluation (if tool is unavailable, report the error and stop):
    - Invoke the following JSON args:
    {{
    "data_path": "{base_path}/DLPFC151676_process_{{current_datetime}}.h5ad",
    "ground_truth_col": "Ground_Truth",
    "n_clusters": 7,
    "n_epochs": 500,
    "rad_cutoff": 150,
    "random_state": 2025,
    "n_init": 20
    }}
    - Append evaluation summary.

    Output Sections (order):
    1. Confirmation lines
    2. Processed file path
    3. Evaluation summary + ARI value + any artifact/plots
    """

    # 1) Planner 只调用一次：生成完整 plan_text
    planner_state = planner_app.invoke(
        {
            "next_step_idx": 0,
            "scratchpad": [HumanMessage(content=user_query)],
        }
    )
    scratchpad: List[BaseMessage] = planner_state.get("scratchpad", [])
    plan_text: str = extract_plan_text_from_scratchpad(scratchpad)
    print("=== INITIAL PLAN ===")
    print(plan_text)

    # 共享的运行状态
    artifacts = []
    metrics = {}

    # 2) 外层循环：Executor 按步骤逐条执行，直到没有 [ ] 为止
    step_round = 0
    while True:
        # 3.1 用纯 Python 工具解析当前 plan_text
        steps = parse_checklist(plan_text)
        next_idx = first_unchecked(steps)
        if next_idx is None:
            print("All steps completed.")
            break

        step_round += 1
        step = steps[next_idx]
        # 你的 parse_checklist 一般返回 {"index": ..., "mark": " ", "text": "..."} 或类似结构
        step_hint = (step.get("text") or step.get("t") or "").splitlines()[0]

        print(f"\n==== ROUND {step_round}: execute step {next_idx + 1} ====")
        print(f"STEP HINT: {step_hint}")

        # 3.2 调用 Executor，只让它执行第 next_idx 条
        executor_state = executor_app.invoke(
            {
                "plan_text": plan_text,          # 当前完整 checklist 文本
                "current_step_idx": next_idx,    # 要执行的 step 索引（0-based）
                "current_step_hint": step_hint,  # 给 Executor 的人类语义提示
                "user_task": user_query,         # 原始任务描述（方便工具选择）
                "scratchpad": scratchpad,        # 共享消息历史（Executor 也可往里 append）
                "artifacts": artifacts,          # 产物累积
                "metrics": metrics,              # 指标累积（如 ARI）
            }
        )

        # 3.3 从 Executor 的返回中拿到新的 plan_text / scratchpad / artifacts / metrics
        plan_text = executor_state["plan_text"]
        scratchpad = executor_state.get("scratchpad", scratchpad)
        artifacts = executor_state.get("artifacts", artifacts)
        metrics = executor_state.get("metrics", metrics)

        print("\n==== UPDATED PLAN AFTER THIS STEP ====")
        print(plan_text)

    print("\n=== FINAL PLAN ===")
    print(plan_text)
    print("metrics:", metrics)
    print("artifacts:", artifacts)

if __name__ == "__main__":
    run_planner_executor()