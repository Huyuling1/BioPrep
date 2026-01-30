import os, datetime
from biomni.agent import A1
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

agent = A1(
    path="biomni_data_test/",
    llm="gpt-4o-2024-05-13",
    api_key=os.getenv("OPENAI_API_KEYv2"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0.0,
    rag_vb="data/db/chroma_langchain_OpenAI_text3_db_0928",
)

current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
# log = agent.go(f"""Clean the spatial transcriptomics dataset (human dorsolateral prefrontal cortex) located at [/home/bingxing2/ailab/raojiyong/datasets/DLPFC151676.h5ad] to prepare it for downstream clustering, while strictly preserving data completeness. And the processed data save as DLPFC151676_process_{current_datetime}.h5ad""")
# log = agent.go(f"""Clean the spatial transcriptomics of human dorsolateral prefrontal cortex at path [/home/bingxing2/ailab/raojiyong/datasets/DLPFC151676.h5ad] for preparing downstream clustering task. Keep the completeness of the processed data. And the processed data save as DLPFC151676_process_{current_datetime}.h5ad""")
log = agent.go(
    f"""Clean the spatial transcriptomics dataset (human dorsolateral prefrontal cortex) located at [/home/bingxing2/ailab/raojiyong/datasets/DLPFC151676.h5ad] to prepare it for downstream clustering, while strictly preserving data completeness. The processed data should be saved as DLPFC151676_process_{current_datetime}.h5ad.

Constraints:
- Only remove all-zero genes and cells failing explicitly stated mitochondrial / low-count thresholds (first propose thresholds, then apply only after a confirmation logic / justification).
- Do NOT subset to highly variable genes; only annotate them (e.g., adata.var['highly_variable']) while keeping the full expression matrix.
- Preserve all metadata: .obs, .var, .obsm (especially any spatial coordinates), and .uns entries (images, color maps, spatial info).
- Produce dry-run QC statistics BEFORE actually filtering: show candidate thresholds and how many cells would be removed. Then apply final chosen thresholds.
- After filtering, produce a final stats table (metric, before, after, delta) and confirm that removed genes are exclusively zero-count genes.
- Keep a raw copy named adata_raw (unmodified) and a processed copy used for saving.
- Save the processed object in the SAME directory with raw data path : DLPFC151676_process_{current_datetime}.h5ad
- Generate a concise Markdown-like QC report summarizing: thresholds proposed, thresholds applied, counts before/after, percent cells removed, number of zero-count genes removed, and confirmation that spatial coordinates remain intact.

Output:
1. QC summary text.
2. Head of key columns in adata.obs and adata.var.
3. Confirmation lines validating no unintended data loss.
4. Final saved file path(s).

Do NOT proceed to clustering; stop after producing the cleaned, completeness-preserving object and report.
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
