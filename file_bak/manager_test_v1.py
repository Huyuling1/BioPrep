import os, datetime
from biomni.agent.a1 import A1
from biomni.agent.a1_manager import A1Manager
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# llm = ChatOpenAI(
#     model="gpt-4o-mini",
#     temperature=0,
#     api_key=os.getenv("OPENAI_API_KEY"),
#     base_url=os.getenv("OPENAI_BASE_URL"),
# )

# resp = llm.invoke([
#     SystemMessage(content="You are concise."),
#     HumanMessage(content="Summarize DNA replication in 10 words.")
# ])

base_agent = A1(
    path="biomni_data_test/",
    # llm="gpt-4.1",
    generate_llm="gpt-4o-mini",
    critic_llm="gpt-4o-mini",
    retriever_llm="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0.0,
    # enable_rag=True,
    # rag_vb="data/db/chroma_langchain_OpenAI_text3_db_0928",
)

agent = A1Manager(
    agent=base_agent,
    enable_manager=True,
    ari_threshold=0.4,
    max_retries=3,
    retry_suffix="The previous attempt did not meet the ARI threshold requirement. Please revise your approach accordingly.",
    reset_between_retries=False,
)

current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
base_path = '/home/bingxing2/ailab/raojiyong/datasets/SC_data'
log, output = agent.go(
    f"""
Plan and execute a complete preprocessing workflow for the spatial transcriptomics dataset (human dorsolateral prefrontal cortex) at [{base_path}/DLPFC151676.h5ad] for downstream clustering with MAXIMAL data retention.

Goal:
- Phase 1: Preprocessing the raw data, and save as DLPFC151676_process_{current_datetime}.h5ad
- Phase 2: Run evaluation on preprocessed data

Using tool for evaluation (if tool is unavailable, report the error and stop):
- Invoke the following args:
{{
  "data_path": "{base_path}/DLPFC151676_process_{current_datetime}.h5ad",
  "ground_truth_col": "Ground_Truth",
  "n_clusters": 7,
  "n_epochs": 500,
  "rad_cutoff": 150,
  "random_state": 2025,
  "n_init": 20
}}

Output Sections (order):
1. Confirmation lines
2. Processed file path
3. Evaluation results + any artifact/plots
"""
)

# 处理: 解码转义的换行/制表符，保留 Markdown 结构
if not isinstance(log, str):
    log_text = str(log)
else:
    log_text = log

# 将字符串中的字面量 \n \t 解码为真实字符，但避免二次解码已正常的换行
if "\\n" in log_text or "\\t" in log_text:
    log_text = log_text.replace("\\n", "\n").replace("\\t", "\t")

# 可选: 去掉多余结尾空行
log_text = log_text.rstrip() + "\n"

# 保存
out_dir = "logs"
os.makedirs(out_dir, exist_ok=True)
ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = os.path.join(out_dir, f"run_log_{ts}.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(log_text)

print(f"Log written to {out_path}")
