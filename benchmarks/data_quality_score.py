import os
import glob
import re
import pandas as pd
import numpy as np
import scanpy as sc
from scipy.sparse import issparse

class ImageSTScorer:
    """
    Evaluates the integration quality of Image-based Spatial Transcriptomics (ST) AnnData files.
    Optionally cross-validates the AnnData object against the original Space Ranger raw data directory.
    """
    def __init__(self, adata_path: str, raw_dir_path: str = None):
        self.adata_path = adata_path
        self.raw_dir_path = raw_dir_path
        self.total_score = 0
        self.max_score = 100
        self.details = {}
        self.feedback = []
        self.adata = None

    def load_data(self) -> bool:
        """Attempt to load the .h5ad file. Returns False if unreadable."""
        try:
            self.adata = sc.read_h5ad(self.adata_path)
            return True
        except Exception as e:
            self.feedback.append(f"FATAL ERROR: Failed to load .h5ad file. {str(e)}")
            self.details['file_load'] = 0
            return False

    def _score_base_structure(self):
        """
        1. Base Structural Score (Max 30 points)
        Evaluates dimension consistency, matrix health (NaNs/negatives), and index uniqueness.
        """
        base_score = 0
        
        # 1.1 Dimensions Check (10 pts)
        if self.adata.X is not None and self.adata.n_obs == self.adata.X.shape[0] and self.adata.n_vars == self.adata.X.shape[1]:
            base_score += 10
            self.details['base_dimension_match'] = 10
        else:
            self.feedback.append("Base: adata.X shape mismatch or missing.")
            self.details['base_dimension_match'] = 0

        # 1.2 Matrix Health Check (10 pts)
        health_score = 10
        if self.adata.X is not None:
            data_arr = self.adata.X.data if issparse(self.adata.X) else self.adata.X
            if np.isnan(data_arr).any():
                health_score -= 5
                self.feedback.append("Base: Found NaNs in the expression matrix.")
            if np.min(data_arr) < 0:
                health_score -= 5
                self.feedback.append("Base: Found negative values in the raw expression matrix.")
        self.details['base_matrix_health'] = health_score
        base_score += health_score

        # 1.3 Index Uniqueness (10 pts)
        if self.adata.obs_names.is_unique and self.adata.var_names.is_unique:
            base_score += 10
            self.details['base_index_uniqueness'] = 10
        else:
            self.feedback.append("Base: obs_names or var_names are not unique.")
            self.details['base_index_uniqueness'] = 0

        self.total_score += base_score

    def _score_image_st_features(self):
        """
        2. Image-based ST Specific Score (Max 40 points)
        Evaluates the presence and integrity of spatial coordinates and multi-modal image dictionaries.
        """
        st_score = 0
        
        # 2.1 Spatial Coordinates Validity (10 pts)
        if 'spatial' in self.adata.obsm.keys() and self.adata.obsm['spatial'].shape[0] == self.adata.n_obs:
            st_score += 10
            self.details['st_obsm_spatial'] = 10
        else:
            self.feedback.append("ST: Missing or malformed 'spatial' coordinates in obsm.")
            self.details['st_obsm_spatial'] = 0

        # 2.2 Image Dictionary Intactness (30 pts total)
        if 'spatial' in self.adata.uns.keys() and len(self.adata.uns['spatial']) > 0:
            st_score += 10
            self.details['st_uns_spatial_structure'] = 10
            
            # 安全提取：检查里面到底是不是字典
            lib_dict = list(self.adata.uns['spatial'].values())[0] 
            
            if isinstance(lib_dict, dict):
                # Sub-check: Images array (10 pts)
                if 'images' in lib_dict and len(lib_dict['images']) > 0:
                    st_score += 10
                    self.details['st_uns_images'] = 10
                else:
                    self.feedback.append("ST: Missing 'images' (hires/lowres) in uns['spatial'].")
                    self.details['st_uns_images'] = 0
                    
                # Sub-check: Scalefactors (10 pts)
                if 'scalefactors' in lib_dict and len(lib_dict['scalefactors']) > 0:
                    st_score += 10
                    self.details['st_uns_scalefactors'] = 10
                else:
                    self.feedback.append("ST: Missing 'scalefactors' in uns['spatial'].")
                    self.details['st_uns_scalefactors'] = 0
            else:
                # 抓到 ReAct 搞破坏：里面根本不是字典！
                self.feedback.append(f"ST: Corrupted data in uns['spatial'] (Expected dict, got {type(lib_dict).__name__}).")
                self.details['st_uns_images'] = 0
                self.details['st_uns_scalefactors'] = 0
        else:
            self.feedback.append("ST: Missing entire 'spatial' metadata dictionary in uns.")
            self.details['st_uns_spatial_structure'] = 0
            self.details['st_uns_images'] = 0
            self.details['st_uns_scalefactors'] = 0

        self.total_score += st_score

    def _score_fidelity_to_raw(self):
        """
        3. Fidelity check against raw Space Ranger directory (Max 30 points)
        Cross-validates barcodes and spatial metadata against the ground truth coordinates file.
        """
        fidelity_score = 0
        
        if not self.raw_dir_path or not os.path.exists(self.raw_dir_path):
            self.feedback.append("Fidelity: Skipped. No valid raw_dir_path provided.")
            self.details['fidelity_barcode_intissue'] = 0
            self.details['fidelity_metadata_retained'] = 0
            return

        # Attempt to locate the 10x spatial coordinates file (handles different Space Ranger versions)
        pos_file = os.path.join(self.raw_dir_path, "spatial", "tissue_positions_list.csv")
        if not os.path.exists(pos_file):
            pos_file = os.path.join(self.raw_dir_path, "spatial", "tissue_positions.csv")

        if os.path.exists(pos_file):
            raw_pos = pd.read_csv(pos_file, header=None)
            # Construct a validation dictionary mapping barcode to in_tissue value {barcode: in_tissue}
            gt_dict = dict(zip(raw_pos[0], raw_pos[1]))
            adata_barcodes = self.adata.obs_names
            
            # 3.1 Barcode Legality & in_tissue Accuracy (15 pts)
            is_subset = all(b in gt_dict for b in adata_barcodes)
            if not is_subset:
                self.feedback.append("Fidelity: Found illegal barcodes in adata that do not exist in raw data!")
                self.details['fidelity_barcode_intissue'] = 0
            else:
                if 'in_tissue' in self.adata.obs.columns:
                    fidelity_score += 5  # Base score for existence
                    try:
                        # Enforce type casting and compare with ground truth
                        current_values = self.adata.obs['in_tissue'].astype(int)
                        gt_values = np.array([gt_dict[b] for b in adata_barcodes])
                        if np.array_equal(current_values, gt_values):
                            fidelity_score += 10  # Full points for 100% accuracy
                            self.details['fidelity_barcode_intissue'] = 15
                        else:
                            mismatch = np.sum(current_values != gt_values)
                            self.feedback.append(f"Fidelity: 'in_tissue' value mismatch in {mismatch} spots.")
                            self.details['fidelity_barcode_intissue'] = 5
                    except Exception as e:
                        self.feedback.append(f"Fidelity: Error validating 'in_tissue': {str(e)}")
                        self.details['fidelity_barcode_intissue'] = 5
                else:
                    self.feedback.append("Fidelity: Missing 'in_tissue' column in adata.obs.")
                    self.details['fidelity_barcode_intissue'] = 0

            # 3.2 Metadata Retention (15 pts)
            if 'array_row' in self.adata.obs.columns and 'array_col' in self.adata.obs.columns:
                fidelity_score += 15
                self.details['fidelity_metadata_retained'] = 15
            else:
                self.feedback.append("Fidelity: Missing 'array_row' and/or 'array_col' in adata.obs.")
                self.details['fidelity_metadata_retained'] = 0
        else:
            self.feedback.append("Fidelity: Could not find tissue_positions.csv in raw directory.")
            self.details['fidelity_barcode_intissue'] = 0
            self.details['fidelity_metadata_retained'] = 0

        self.total_score += fidelity_score

    def evaluate(self) -> dict:
        """Executes the full evaluation pipeline and returns the scorecard dictionary."""
        if not self.load_data():
            return {"total_score": 0, "status": "load_failed", "feedback": self.feedback}

        self._score_base_structure()
        self._score_image_st_features()
        self._score_fidelity_to_raw()

        return {
            "total_score": self.total_score,
            "max_score": self.max_score,
            "details": self.details,
            "feedback": self.feedback
        }
    
def run_comparative_benchmark(agent_dirs: dict, raw_base_dir: str, output_csv: str = "MultiAgent_vs_ReAct_Benchmark.csv"):
    """
    Traverses the output directories of multiple agents, evaluates integration quality 
    against raw data, and aggregates the results into a comparative benchmark report.
    """
    print(f"🏆 Starting Agent Integration Benchmark Arena 🏆\n" + "="*50)
    
    results_list = []
    
    # Iterate through the target agent directories
    for agent_name, agent_dir in agent_dirs.items():
        if not os.path.exists(agent_dir):
            print(f"⚠️ Warning: Directory not found: {agent_dir}. Skipping {agent_name}.")
            continue
            
        h5ad_files = glob.glob(os.path.join(agent_dir, "*.h5ad"))
        print(f"\n📁 Evaluating output for [{agent_name}] ({len(h5ad_files)} files found)...")
        
        for file_path in h5ad_files:
            filename = os.path.basename(file_path)
            
            # Regex extraction logic: Extract the core ID (e.g., "151507") from "DLPFC_151507_timestamp.h5ad"
            match = re.search(r'DLPFC_([0-9a-zA-Z]+)', filename)
            if not match:
                print(f"  [Skip] Unable to extract Sample ID from filename: {filename}")
                continue
                
            sample_id = match.group(1)
            
            # Construct the corresponding raw data directory path
            raw_dir_path = os.path.join(raw_base_dir, sample_id)
            
            if not os.path.exists(os.path.join(raw_dir_path, "spatial")):
                print(f"  [Warning] Raw spatial directory not found for {sample_id} at: {raw_dir_path}")
            
            print(f"  ▶️ Scoring: {filename} -> Matched Raw ID: {sample_id}")
            
            # Initialize and run the scorer
            scorer = ImageSTScorer(adata_path=file_path, raw_dir_path=raw_dir_path)
            eval_res = scorer.evaluate()
            
            # Compile the evaluation record
            record = {
                "Agent_Type": agent_name,          
                "Sample_ID": sample_id,
                "Filename": filename,              
                "Total_Score": eval_res.get("total_score", 0),
                "Status": "Success" if eval_res.get("total_score", 0) > 0 else "Failed",
                **eval_res.get("details", {}),     
                "Feedback_Log": " | ".join(eval_res.get("feedback", []))
            }
            results_list.append(record)

    # Exit early if no records were processed
    if not results_list:
        print("\n❌ No evaluation results generated. Please verify your directory paths.")
        return

    # 1. Compile the detailed summary DataFrame
    df = pd.DataFrame(results_list)
    df = df.fillna(0) # Standardize missing scores to 0
    
    # Export the detailed metrics to CSV
    df.to_csv(output_csv, index=False)
    print(f"\n✅ Detailed benchmark results saved to: {output_csv}")
    
    # 2. Compute aggregate statistics (Mean ± Std) grouped by Agent Type
    print("\n" + "="*50)
    print("📊 Final Comparative Benchmark Summary (Mean ± Std)")
    print("="*50)
    
    # Isolate numeric score columns for statistical aggregation
    score_columns = [col for col in df.columns if col not in ["Agent_Type", "Sample_ID", "Filename", "Status", "Feedback_Log"]]
    
    # Group and aggregate
    summary_df = df.groupby('Agent_Type')[score_columns].agg(['mean', 'std']).round(2)
    
    # Transpose for optimal terminal display readability
    print(summary_df.T)
    
    return df, summary_df

# ==========================================
# 🎯 Execution Entry Point
# ==========================================
if __name__ == "__main__":
    # Define agent output directories
    my_agent_dirs = {
        "BioPrep_MultiAgent": "/mnt/shared-storage-user/huyuling/DLPFC_integrated_data_origin_BioPrep",
        "ReAct_SingleAgent": "/mnt/shared-storage-user/huyuling/DLPFC_integrated_data_origin_react"
    }
    
    # Define ground truth raw data directory
    my_raw_dir = "/mnt/shared-storage-user/huyuling/DLPFC_raw_data"
    
    # Execute the benchmarking pipeline
    df_details, df_summary = run_comparative_benchmark(
        agent_dirs=my_agent_dirs,
        raw_base_dir=my_raw_dir,
        output_csv="/home/huyuling/BioPrep/ST_Integration_Benchmark_Results.csv"
    )