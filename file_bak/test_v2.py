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
    enable_rag=False,
    # rag_vb="data/db/chroma_langchain_OpenAI_text3_db_0928",
)

current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
log = agent.go(
    f"""Clean the spatial transcriptomics dataset (human dorsolateral prefrontal cortex) at [/home/bingxing2/ailab/raojiyong/datasets/DLPFC151676.h5ad] for downstream clustering with MAXIMAL data retention.

Goal:
- Save processed file (same directory) as DLPFC151676_process_{current_datetime}.h5ad
- Do NOT run clustering (unless eval_sc tool is invoked at the end, see optional step)

QC Rules (concise):
1. Keep full gene matrix; drop ONLY all-zero genes.
2. Propose cell filters (min counts / min genes / max mitochondrial %) -> show DRY-RUN counts first.
3. Apply filters only after logging; if removal >5% cells, require explicit justification.
4. Do NOT subset to highly variable genes (just annotate adata.var['highly_variable']).
5. Preserve all: .obs, .var, .obsm (spatial), .uns (images, spatial meta).
6. Keep an untouched copy adata_raw.
7. Confirm spatial coordinates still present after processing.

Report must include:
- Thresholds proposed vs applied.
- Counts before/after (cells, genes), deltas, % cells removed.
- Number of zero-count genes removed.
- Head of key columns in adata.obs / adata.var.
- Explicit confirmations:
  * "Genes removed == zero-count genes only: YES/NO"
  * "Spatial coordinates retained: YES/NO"
- Final processed file path.

End-to-End Evaluation (Check if eval_sc tool is available, or report the error):
- Run eval_sc on the saved processed file (STAGATE rad_cutoff=150, n_epochs=500, KMeans k=7).
- Compute ARI.
- Save figure: DLPFC151676_umap_STAGATE.png
- Save metrics JSON: DLPFC151676_eval_metrics.json
- Append evaluation summary (params + ARI).

Output Sections (order):
1. QC summary
2. obs / var heads
3. Confirmation lines
4. Processed file path
5. (Optional) Evaluation summary + artifact paths

Stop after these outputs.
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
