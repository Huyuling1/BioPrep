import os, datetime
from biomni.agent import A1
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import STAGATE_pyG

agent = A1(
    path="biomni_data_test/",
    llm="gpt-4.1",
    api_key='sk-T8u58bNUwGFMhvdGdtWgvPqCVm0UTMEBffNwVQ73z93os3JW',
    base_url='http://35.220.164.252:3888/v1',
    temperature=0.0,
    source='Custom',
)

current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
base_path = "/mnt/shared-storage-user/ai4sdata2-share/zhaorunkai/st_data/151676"
user_query = f"""
You are a scientific data integration agent for spatial transcriptomics.

Your task is to integrate all relevant files under {base_path} into a single
AnnData (.h5ad) dataset that can be directly used by STAGATE_pyG.

Do NOT hard-code the required schema.
Instead, infer the required structure, keys, and semantics by inspecting
the reference dataset: "/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC151676_process_v5.h5ad"

Output:
- Save the result as `/mnt/shared-storage-user/ai4sdata2-share/zhaorunkai/st_data/151676_merged/stagate_ready_{current_datetime}.h5ad`
    """
log = agent.go(user_query)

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