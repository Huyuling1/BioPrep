from __future__ import annotations

import datetime
import os
import sys
import time

from biomni.agent.react import react
from biomni.config import default_config


class DualLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def build_agent():
    agent = react(path=default_config.path)
    agent.configure(plan=True, reflect=True, data_lake=False, library_access=False)
    return agent


def save_graph_image(output_path="/home/huyuling/eva_Biomni/Biomni/react_graph.png"):
    agent = build_agent()
    png_data = agent.app.get_graph().draw_mermaid_png()
    with open(output_path, "wb") as f:
        f.write(png_data)
    print(f"Graph saved to: {output_path}")


def launch_clustering_preprocessing():
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base_path = "/home/huyuling/eva_Biomni/Biomni/integrated_data"
    preprocess_path = "/home/huyuling/eva_Biomni/Biomni/preprocessed_data"

    log_filename = f"{preprocess_path}/react_run_log_cluster_{current_datetime}.txt"
    logger = DualLogger(log_filename)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = logger
    sys.stderr = logger

    try:
        print(f"\n{'='*60}")
        print(f"Task: clustering_preprocessing (ReAct agent)")
        print(f"Timestamp: {current_datetime}")
        print(f"LLM: {default_config.llm}")
        print(f"Log file: {log_filename}")
        print(f"{'='*60}")

        user_query = f"""
You are an expert computational biologist agent specializing in spatial transcriptomics.
Your task is to preprocess the raw spatial transcriptomics dataset located at {base_path}/DLPFC151507.h5ad to prepare it for downstream spatial clustering.

Goal:
- Phase 1: Preprocessing. Perform standard spatial transcriptomics preprocessing (e.g., QC, normalization, log-transformation, and highly variable gene selection) to optimize the data for spatial clustering.
  Save the processed AnnData object as: {preprocess_path}/{current_datetime}.h5ad
- Phase 2: Evaluation. Validate your preprocessing strategy via evalutation tool. The processed data must achieve an Adjusted Rand Index (ARI) of >= 0.35.

Using tool for evaluation (if tool is unavailable, report the error and stop):
- SELECT and INVOKE the appropriate evaluation tool using the following JSON arguments:
{{
  "data_path": "{preprocess_path}/{current_datetime}.h5ad",
  "ari_threshold": 0.35,
  "ground_truth_col": "Ground_Truth",
  "n_clusters": 7,
  "n_epochs": 500,
  "rad_cutoff": 150,
  "random_state": 2025,
  "n_init": 20
}}
- Check the 'status' returned by the tool. If the status is 'fail' or 'error', report the detailed tool logs and STOP.
- ONLY if the status is 'success', proceed to generate the final output.

Output Sections (Strict Order):
1. Preprocessing Summary: Briefly detail the analytical steps applied (e.g., minimum counts filtering, normalization method used, number of HVGs retained).
2. Saved File Path: The absolute path to the successfully preprocessed .h5ad file.
3. Evaluation Results: State the final ARI value and provide the path to the generated UMAP plot.
"""

        agent = build_agent()
        t_start = time.time()
        log, result = agent.go(user_query)
        elapsed = time.time() - t_start
        print("\n[Final Answer]")
        print(result)
        print(f"\n[Metrics]")
        print(f"  Time elapsed : {elapsed:.1f}s")
        print(f"  ReAct steps  : {agent.metrics['react_steps']}")
        print(f"  Actions      : {agent.metrics['actions']}")
        print(f"  Input tokens : {agent.metrics['input_tokens']}")
        print(f"  Output tokens: {agent.metrics['output_tokens']}")
        print(f"  Total tokens : {agent.metrics['total_tokens']}")

    except Exception as e:
        import traceback
        print(f"✗ Failed: clustering_preprocessing")
        print(f"    Error: {e}")
        traceback.print_exc()

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        logger.close()


def launch_data_integration(folder_name: str):
    base_path = "/mnt/shared-storage-user/huyuling/DLPFC_raw_data"
    merged_path = "/mnt/shared-storage-user/huyuling/DLPFC_integrated_data_origin_react"
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")

    log_filename = f"{merged_path}/run_log_{folder_name}_{current_datetime}.txt"
    logger = DualLogger(log_filename)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = logger
    sys.stderr = logger

    try:
        print(f"\n{'='*60}")
        print(f"Processing single folder: {folder_name} (ReAct agent)")
        print(f"Timestamp: {current_datetime}")
        print(f"LLM: {default_config.llm}")
        print(f"Log file: {log_filename}")
        print(f"{'='*60}")

        user_query = f"""
You are a scientific data integration agent for transcriptomics. Assemble the raw datasets located at [{base_path}/{folder_name}] into a standard AnnData format.

Goal:Integrate the raw files into an AnnData (.h5ad) object. This MUST be a pure structural assembly step with MAXIMAL data retention. Do NOT perform any preprocessing, filtering, normalization, or value modification. Save the output to: {merged_path}/DLPFC_{folder_name}_{current_datetime}.h5ad

Output Sections (order):
1. Confirmation lines: Briefly state the data type identified, the file formats detected, and the integration method used.
2. Path of successfully integrated file
3. Structure of successfully integrated file: Print the AnnData object representation (e.g., showing n_obs, n_vars, obs, var, obsm, uns).
"""

        agent = build_agent()
        t_start = time.time()
        log, result = agent.go(user_query)
        elapsed = time.time() - t_start
        print("\n[Final Answer]")
        print(result)
        print(f"\n[Metrics]")
        print(f"  Time elapsed : {elapsed:.1f}s")
        print(f"  ReAct steps  : {agent.metrics['react_steps']}")
        print(f"  Actions      : {agent.metrics['actions']}")
        print(f"  Input tokens : {agent.metrics['input_tokens']}")
        print(f"  Output tokens: {agent.metrics['output_tokens']}")
        print(f"  Total tokens : {agent.metrics['total_tokens']}")

    except Exception as e:
        import traceback
        print(f"✗ Failed: {folder_name}")
        print(f"    Error: {e}")
        traceback.print_exc()

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        logger.close()


def launch_deconvolution_preprocessing(spatial_data_path: str, sc_reference_path: str):
    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = os.path.dirname(spatial_data_path)
    spatial_basename = os.path.splitext(os.path.basename(spatial_data_path))[0]
    output_path = f"{output_dir}/{spatial_basename}_deconv_ready_{current_datetime}.h5ad"

    log_filename = f"{output_dir}/react_run_log_deconv_{spatial_basename}_{current_datetime}.txt"
    logger = DualLogger(log_filename)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = logger
    sys.stderr = logger

    try:
        print(f"\n{'='*60}")
        print(f"Task: deconvolution_preprocessing (ReAct agent)")
        print(f"Spatial: {spatial_data_path}")
        print(f"Reference: {sc_reference_path}")
        print(f"Timestamp: {current_datetime}")
        print(f"LLM: {default_config.llm}")
        print(f"Log file: {log_filename}")
        print(f"{'='*60}")

        user_query = f"""
You are a scientific data preprocessing agent preparing spatial transcriptomics data for cell type deconvolution.

Input data:
- Spatial transcriptomics (ST) dataset: {spatial_data_path}
- Single-cell RNA-seq reference dataset: {sc_reference_path}
  (The reference must contain a cell type annotation column, typically named 'cell_type' or similar — inspect obs columns to identify it.)

Your goal is to preprocess BOTH datasets so that they are compatible as inputs to standard deconvolution tools (e.g., Cell2location, RCTD, SPOTlight).

**Phase 1 — Inspect inputs**
- Load both h5ad files and print their shapes, obs columns, var columns, and .X data range.
- Identify the cell type annotation column in the reference.
- Check whether .X contains raw counts (integers) or normalized values for both datasets.
  Deconvolution tools require raw counts — if normalized, report this clearly and stop.

**Phase 2 — Preprocessing**
Apply the following steps to BOTH datasets independently:
1. **Gene filtering**: Remove genes expressed in fewer than 10 cells/spots (min_cells=10).
2. **Cell/spot filtering**: Remove cells/spots with fewer than 200 genes detected (min_genes=200).
   For the ST dataset, also remove spots with total counts below the 1st percentile.
3. **Find shared genes**: Compute the intersection of genes present in both datasets.
   ASSERT that the shared gene set contains at least 2000 genes; if not, report and stop.
4. **Subset to shared genes**: Subset both datasets to only the shared genes (preserve raw counts in .X).
5. **Ensure raw counts**: Both datasets must retain integer raw counts in .X after subsetting.
   Do NOT normalize, scale, or log-transform.

**Phase 3 — Annotate and save**
- Add a column 'dataset' to ST obs with value 'spatial'.
- Store the cell type annotation column name in ST .uns['cell_type_col'] (copy from reference).
- Store the list of shared genes in both objects' .uns['shared_genes'].
- Print final shapes and obs/var column summary for both processed datasets.
- Save the processed ST dataset to: {output_path}
- Save the processed reference dataset to: {output_dir}/sc_reference_deconv_ready_{current_datetime}.h5ad

**Output Sections (order):**
1. Input inspection summary (shapes, annotation column, data type)
2. Preprocessing steps applied and cell/gene counts before/after each filter
3. Shared gene count
4. Saved file paths
"""

        agent = build_agent()
        t_start = time.time()
        log, result = agent.go(user_query)
        elapsed = time.time() - t_start
        print("\n[Final Answer]")
        print(result)
        print(f"\n[Metrics]")
        print(f"  Time elapsed : {elapsed:.1f}s")
        print(f"  ReAct steps  : {agent.metrics['react_steps']}")
        print(f"  Actions      : {agent.metrics['actions']}")
        print(f"  Input tokens : {agent.metrics['input_tokens']}")
        print(f"  Output tokens: {agent.metrics['output_tokens']}")
        print(f"  Total tokens : {agent.metrics['total_tokens']}")

    except Exception as e:
        import traceback
        print(f"✗ Failed: deconvolution_preprocessing")
        print(f"    Error: {e}")
        traceback.print_exc()

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        logger.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ReAct Agent (baseline)")
    parser.add_argument(
        "--task",
        choices=["cluster", "integrate", "deconvolve"],
        default="cluster",
        help="Task to run: cluster (default), integrate, deconvolve",
    )
    parser.add_argument("--folder", default="151507", help="Folder name for integrate task")
    parser.add_argument("--spatial", help="Path to spatial h5ad for deconvolve task")
    parser.add_argument("--reference", help="Path to scRNA-seq reference h5ad for deconvolve task")
    parser.add_argument("--graph", action="store_true", help="Save LangGraph structure image and exit")
    parser.add_argument("--graph-output", default="react_graph.png", help="Output path for graph image")
    args = parser.parse_args()

    if args.graph:
        save_graph_image(args.graph_output)
    elif args.task == "cluster":
        launch_clustering_preprocessing()
    elif args.task == "integrate":
        launch_data_integration(args.folder)
    elif args.task == "deconvolve":
        if not args.spatial or not args.reference:
            parser.error("--spatial and --reference are required for deconvolve task")
        launch_deconvolution_preprocessing(args.spatial, args.reference)
