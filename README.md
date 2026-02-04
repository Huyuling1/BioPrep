# Biomni 空间转录组数据处理项目

本项目为基于 Biomni 多智能体系统的空间转录组数据自动化处理流程，主要用于 DLPFC（人类背外侧前额叶皮层）数据集的预处理、整合与评估。

---

## 1. 环境配置

### 1.1 安装依赖

创建并激活 Biomni 环境：

```bash
conda create -n biomni_e1 python=3.11 -y
conda activate biomni_e1
```

安装项目依赖：

```bash
pip install -r requirements.txt
```

### 1.2 配置环境变量

在项目根目录创建 `.env` 文件，配置以下环境变量：

```env
# LLM模型配置
BIOMNI_LLM=gpt-4o-mini
BIOMNI_SOURCE="Custom"
BIOMNI_API_KEY=""
BIOMNI_BASE_URL=""

# 各个智能体单独配置（可选，默认使用全局配置）
BIOMNI_PLANNER_LLM="intern-s1"
BIOMNI_EXECUTOR_LLM="intern-s1"
BIOMNI_EVALUATOR_LLM="intern-s1"
BIOMNI_REFLECTOR_LLM="intern-s1"


# 超时设置（默认600秒）
BIOMNI_TIMEOUT_SECONDS=600

OPENAI_API_KEY=""
OPENAI_BASE_URL=""
ANTHROPIC_API_KEY=""

# HTTP验证（可选，默认True）
BIOMNI_HTTP_VERIFY=True
```

---

## 2. 数据路径

项目使用以下数据路径结构（你需要自己的目录里建一个DLPFC的数据文件夹）：

| 路径 | 描述 |
|------|------|
| `/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC` | 原始 DLPFC 数据目录（包含 12 个子文件夹：151507-151510, 151669-151676） |
| `/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC_merged_v2` | 合并后的数据输出目录 |
| `/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC151676.h5ad` | 单样本原始数据 |
| `/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC151676_process_v5.h5ad` | 参考数据集（用于推断 schema） |

---

## 3. 任务说明

### 3.1 任务一：批量数据整合 (`merge_dlpfc_data.py`)

**功能**：批量处理 12 个 DLPFC 样本，将每个样本的多个文件整合为单个 AnnData (.h5ad) 文件。

**入口函数**：`launch_research()`

**处理流程**：
1. 遍历 12 个样本文件夹（151507, 151508, ..., 151676）
2. 对每个样本，调用 `run_with_reflection()` 执行多智能体协作：
   - **Planner**：规划任务步骤
   - **Executor**：执行预处理代码
   - **Evaluator**：评估数据质量
   - **Reflector**：反思并优化流程
3. 将整合后的数据保存为 `DLPFC_{folder_name}_{timestamp}.h5ad`

**运行方式**：

```bash
python merge_dlpfc_data.py
```

**输出**：
- 输入和输出的目录都是在prompt里给定

---

### 3.2 任务二：单样本预处理与评估 (`orchestrator.py`)

**功能**：对单个 DLPFC 样本进行预处理和聚类评估，支持多轮反思优化。

**入口函数**：`launch_research()`

**处理流程**：
1. **Phase 1 - 预处理**：
   - 加载原始 `.h5ad` 文件
   - 执行数据清洗（最大化数据保留）
   - 保存预处理后的文件

2. **Phase 2 - 评估**：
   - 使用 STAGATE_pyG 进行空间聚类
   - 计算 ARI（Adjusted Rand Index）指标
   - 目标：ARI > 0.4

**核心函数**：

| 函数 | 描述 |
|------|------|
| `run_once()` | 单次执行多智能体流程 |
| `run_with_reflection()` | 多轮反思执行（默认最多3轮） |
| `_start_shared_kernel()` | 启动共享 Jupyter Kernel（跨智能体状态持久化） |
| `_build_core_agents()` | 构建 Executor 和 Evaluator 智能体 |

**运行方式**：

```bash
python orchestrator.py
```

**评估参数**（可在代码中配置）：

```python
{
    "data_path": "<预处理后的文件路径>",
    "ground_truth_col": "Ground_Truth",
    "n_clusters": 7,
    "n_epochs": 500,
    "rad_cutoff": 150,
    "random_state": 2025,
    "n_init": 20
}
```

---

## 4. 多智能体架构

项目采用四智能体协作架构：

```
┌─────────────────────────────────────────────────────────────┐
│                      Orchestrator                           │
│         (管理 Jupyter Kernel + Memory + Run Logger)          │
└─────────────────────────────────────────────────────────────┘
                              │
         ┌────────────────────┼────────────────────┐
         ▼                    ▼                    ▼
    ┌─────────┐         ┌───────────┐        ┌───────────┐
    │ Planner │ ──────► │ Executor  │ ◄────► │ Evaluator │
    │ (规划)   │         │ (执行)     │        │ (评估)     │
    └─────────┘         └───────────┘        └───────────┘
         ▲                    │                    │
         │                    └────────┬───────────┘
         │                             ▼
         │                      ┌───────────┐
         └───────────────────── │ Reflector │
                                │ (反思)     │
                                └───────────┘
```

**关键特性**：
- **共享 Jupyter Kernel**：Executor 和 Evaluator 共享内核，实现变量持久化
- **三层记忆系统**：短期（Blackboard）、长期（Skill Library + Knowledge Graph）
- **性能感知反思**：只采纳能提升指标的优化建议

---

## 5. 许可证

本项目基于 Apache 2.0 许可证，部分集成工具和数据库可能有更严格的许可限制，商业使用前请仔细审查。
