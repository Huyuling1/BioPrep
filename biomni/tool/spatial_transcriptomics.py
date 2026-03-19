import datetime
import os
import pandas as pd
import numpy as np
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
import matplotlib.pyplot as plt
import STAGATE_pyG
import h5py
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

def evaluate_preprocessing_via_stagateclustering(
    data_path: str, 
    ari_threshold: float = 0.3, 
    ground_truth_col: str = "Ground_Truth", 
    n_clusters: int = 7, 
    n_epochs: int = 500, 
    rad_cutoff: int = 150, 
    random_state: int = 2025, 
    n_init: int = 20
) -> dict:
    """
    Evaluate the quality of single-cell or spatial transcriptomics data preprocessing 
    via the STAGATE spatial graph clustering task.
    
    Args:
        data_path: Path to the preprocessed .h5ad file.
        ari_threshold: The minimum ARI score required to consider the preprocessing successful.
        ground_truth_col: Column name in adata.obs containing the true clustering labels.
        n_clusters: Target number of clusters for KMeans.
        n_epochs: Number of training epochs for the STAGATE model.
        rad_cutoff: Radius cutoff for building the spatial network in STAGATE.
        random_state: Random seed for reproducibility.
        n_init: Number of time the k-means algorithm will be run with different centroid seeds.
        
    Returns:
        A dictionary containing the evaluation results: 
        {"status": "success"|"fail"|"error", "ARI": float, "log": str}
    """
    steps = []
    
    # 1. Load data and perform pre-checks
    try:
        adata = sc.read(data_path)
        steps.append(f"Successfully loaded data from {data_path}.")
        steps.append(f"Data dimensions: {adata.n_obs} cells/spots and {adata.n_vars} genes.")
    except Exception as e:
        return {"status": "error", "ARI": 0.0, "log": f"Execution Error: Failed to load data: {str(e)}"}

    # Check: Did preprocessing drop the ground truth labels?
    if ground_truth_col not in adata.obs.columns:
        error_msg = f"Execution Error: '{ground_truth_col}' column not found in adata.obs. Preprocessing might have dropped it."
        return {"status": "error", "ARI": 0.0, "log": error_msg}
        
    # Check: STAGATE requires spatial coordinates
    if 'spatial' not in adata.obsm.keys():
        error_msg = "Execution Error: 'spatial' coordinates not found in adata.obsm. STAGATE requires spatial information."
        return {"status": "error", "ARI": 0.0, "log": error_msg}

    try:
        # 2. Run STAGATE spatial network construction and training
        steps.append(f"Building spatial network with rad_cutoff={rad_cutoff}...")
        STAGATE_pyG.Cal_Spatial_Net(adata, rad_cutoff=rad_cutoff)
        STAGATE_pyG.Stats_Spatial_Net(adata)
        
        steps.append(f"Training STAGATE model for {n_epochs} epochs...")
        adata = STAGATE_pyG.train_STAGATE(adata, n_epochs=n_epochs)
        
        # 3. Dimensionality reduction and clustering
        sc.pp.neighbors(adata, use_rep='STAGATE')
        sc.tl.umap(adata)
        
        steps.append(f"Running KMeans clustering (n_clusters={n_clusters})...")
        estimator = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
        adata.obs['kmeans'] = estimator.fit(adata.obsm['STAGATE']).labels_
        adata.obs['kmeans'] = adata.obs['kmeans'].astype('int').astype('category')
        
        # 4. Calculate ARI and evaluate against threshold
        obs_df = adata.obs.dropna(subset=['kmeans', ground_truth_col])
        ARI = adjusted_rand_score(obs_df['kmeans'], obs_df[ground_truth_col])
        steps.append(f"Calculated Adjusted Rand Index (ARI): {ARI:.4f}")
        
        # Threshold logic check
        if ARI >= ari_threshold:
            eval_status = "success"
            steps.append(f"Evaluation PASSED: ARI ({ARI:.4f}) meets the threshold (>= {ari_threshold}).")
        else:
            eval_status = "fail"
            steps.append(f"Evaluation FAILED: ARI ({ARI:.4f}) is below the threshold (< {ari_threshold}).")
        
        # 5. Visualization and saving plots
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("figs", exist_ok=True) 
        save_path = f"figs/umap_stagate_{ts}.png"
        
        plt.rcParams["figure.figsize"] = (3, 3)
        sc.pl.umap(adata, color=['kmeans', ground_truth_col], 
                   title=[f'STAGATE (ARI={ARI:.2f})', ground_truth_col], show=False)
        
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close() 
        steps.append(f"UMAP plot generated and saved to {save_path}")
        
        return {
            "status": eval_status,
            "ARI": float(ARI),
            "log": "\n".join(steps)
        }

    except Exception as e:
        steps.append(f"An unexpected execution error occurred during model evaluation: {str(e)}")
        return {
            "status": "error",
            "ARI": 0.0,
            "log": "\n".join(steps)
        }


def _has_nan(X) -> bool:
    """Return True if matrix X contains any NaN values (handles sparse and dense)."""
    if sp.issparse(X):
        return bool(np.isnan(X.data).any()) if X.data.size > 0 else False
    return bool(np.isnan(X).any())


def _has_negative(X) -> bool:
    """Return True if matrix X contains any negative values (handles sparse and dense)."""
    if sp.issparse(X):
        return bool(X.data.min() < 0) if X.data.size > 0 else False
    return bool((X < 0).any())


def evaluate_single_cell_integration(h5ad_path: str) -> dict:
    """
    Validate a single-cell RNA-seq h5ad file assembled from raw fragments.

    Checks performed:
    1. File exists and is readable.
    2. Expression matrix dimensions are non-zero.
    3. obs/var indices are not plain integer sequences (which would indicate
       that real barcodes or gene IDs were lost during assembly).
    4. Expression matrix (.X) is present and contains no NaN values.

    Args:
        h5ad_path: Path to the assembled .h5ad file.

    Returns:
        dict with keys:
            - status  : "pass" or "fail"
            - errors  : list of error/warning strings
            - summary : human-readable one-line result
    """
    results = {"status": "pass", "errors": []}

    if not os.path.exists(h5ad_path):
        return {"status": "fail", "errors": ["Assembled .h5ad file not found."],
                "summary": "FAIL — file not found."}

    try:
        adata = ad.read_h5ad(h5ad_path)

        # 1. Non-zero dimensions
        if adata.n_obs == 0 or adata.n_vars == 0:
            results["status"] = "fail"
            results["errors"].append(
                f"Empty matrix: {adata.n_obs} cells × {adata.n_vars} genes. "
                "Some source files may not have been read correctly."
            )

        # 2. Index sanity — warn if obs or var index looks like plain integers
        if pd.api.types.is_numeric_dtype(adata.obs.index) or \
                pd.api.types.is_numeric_dtype(adata.var.index):
            results["errors"].append(
                "Warning: obs or var index appears to be a plain integer sequence. "
                "Real barcodes or gene IDs may have been lost."
            )

        # 3. Expression matrix presence and NaN check
        if adata.X is None:
            results["status"] = "fail"
            results["errors"].append("Expression matrix (adata.X) is missing.")
        elif _has_nan(adata.X):
            results["status"] = "fail"
            results["errors"].append("Expression matrix contains NaN values.")

    except Exception as e:
        results["status"] = "fail"
        results["errors"].append(f"Failed to read or parse .h5ad file: {e}")

    results["summary"] = (
        f"PASS — {adata.n_obs} cells × {adata.n_vars} genes."
        if results["status"] == "pass"
        else "FAIL — " + "; ".join(results["errors"])
    )
    return results


def evaluate_image_based_integration(h5ad_path: str) -> dict:
    """
    Validate a single-sample image-based spatial transcriptomics h5ad file
    (e.g., 10x Visium) assembled from raw fragments.

    Checks performed:
    1. File exists and is readable.
    2. Expression matrix dimensions are non-zero.
    3. Spatial coordinate array (.obsm['spatial']) exists and has shape (n_spots, 2).
    4. Spatial image metadata (.uns['spatial']) exists with at least one library entry
       containing 'images' and 'scalefactors'.

    Args:
        h5ad_path: Path to the assembled .h5ad file.

    Returns:
        dict with keys:
            - status  : "pass" or "fail"
            - errors  : list of error/warning strings
            - summary : human-readable one-line result
    """
    results = {"status": "pass", "errors": []}

    if not os.path.exists(h5ad_path):
        return {"status": "fail", "errors": ["Assembled .h5ad file not found."],
                "summary": "FAIL — file not found."}

    try:
        adata = ad.read_h5ad(h5ad_path)

        # 1. Non-zero dimensions
        if adata.n_obs == 0 or adata.n_vars == 0:
            results["status"] = "fail"
            results["errors"].append(
                f"Empty matrix: {adata.n_obs} spots × {adata.n_vars} genes."
            )

        # 2. Spatial coordinate array
        if "spatial" not in adata.obsm:
            results["status"] = "fail"
            results["errors"].append("Missing spatial coordinate array (adata.obsm['spatial']).")
        elif adata.obsm["spatial"].shape != (adata.n_obs, 2):
            results["status"] = "fail"
            results["errors"].append(
                f"Spatial coordinate shape {adata.obsm['spatial'].shape} "
                f"does not match number of spots ({adata.n_obs})."
            )

        # 3. Image metadata
        if "spatial" not in adata.uns:
            results["status"] = "fail"
            results["errors"].append("Missing spatial image metadata (adata.uns['spatial']).")
        else:
            library_ids = list(adata.uns["spatial"].keys())
            if len(library_ids) != 1:
                results["errors"].append(
                    f"Warning: expected 1 library entry for a single sample, "
                    f"found {len(library_ids)}: {library_ids}."
                )
            for lib_id in library_ids:
                spatial_info = adata.uns["spatial"][lib_id]
                if "images" not in spatial_info or not spatial_info["images"]:
                    results["status"] = "fail"
                    results["errors"].append(
                        f"Library '{lib_id}' is missing image data ('hires' or 'lowres')."
                    )
                if "scalefactors" not in spatial_info:
                    results["status"] = "fail"
                    results["errors"].append(
                        f"Library '{lib_id}' is missing scale factors (scalefactors)."
                    )

    except Exception as e:
        results["status"] = "fail"
        results["errors"].append(f"Failed to read or parse .h5ad file: {e}")

    results["summary"] = (
        f"PASS — {adata.n_obs} spots × {adata.n_vars} genes."
        if results["status"] == "pass"
        else "FAIL — " + "; ".join(results["errors"])
    )
    return results


def evaluate_sequence_based_integration(h5ad_path: str) -> dict:
    """
    Validate a single-sample sequence-based spatial transcriptomics h5ad file
    (e.g., Stereo-seq, Slide-seq, HDST) assembled from raw fragments.

    Checks performed:
    1. File exists and is readable.
    2. Expression matrix dimensions are non-zero.
    3. Expression matrix (.X) is present, contains no NaN values, and no
       negative counts (invalid for UMI/count data).
    4. Spatial coordinate array (.obsm['spatial']) exists, has the correct
       number of rows, consists of numeric values, and is not all-zero.

    Args:
        h5ad_path: Path to the assembled .h5ad file.

    Returns:
        dict with keys:
            - status  : "pass" or "fail"
            - errors  : list of error/warning strings
            - summary : human-readable one-line result
    """
    results = {"status": "pass", "errors": []}

    if not os.path.exists(h5ad_path):
        return {"status": "fail", "errors": ["Assembled .h5ad file not found."],
                "summary": "FAIL — file not found."}

    try:
        adata = ad.read_h5ad(h5ad_path)

        # 1. Non-zero dimensions
        if adata.n_obs == 0 or adata.n_vars == 0:
            results["status"] = "fail"
            results["errors"].append(
                f"Empty matrix: {adata.n_obs} bins/beads × {adata.n_vars} genes."
            )
            results["summary"] = "FAIL — " + "; ".join(results["errors"])
            return results  # abort early; subsequent checks would error on empty data

        # 2. Expression matrix
        if adata.X is None:
            results["status"] = "fail"
            results["errors"].append("Expression matrix (adata.X) is missing.")
        else:
            if _has_nan(adata.X):
                results["status"] = "fail"
                results["errors"].append("Expression matrix contains NaN values.")
            if _has_negative(adata.X):
                results["status"] = "fail"
                results["errors"].append(
                    "Expression matrix contains negative values, which are invalid for count/UMI data."
                )

        # 3. Spatial coordinates
        if "spatial" not in adata.obsm:
            results["status"] = "fail"
            results["errors"].append(
                "Missing spatial coordinate array (adata.obsm['spatial'])."
            )
        else:
            coords = adata.obsm["spatial"]

            if coords.shape[0] != adata.n_obs:
                results["status"] = "fail"
                results["errors"].append(
                    f"Coordinate row count ({coords.shape[0]}) does not match "
                    f"number of bins/beads ({adata.n_obs})."
                )

            if coords.shape[1] not in (2, 3):
                results["errors"].append(
                    f"Warning: spatial coordinates are expected to be 2D or 3D, "
                    f"but found {coords.shape[1]} dimensions."
                )

            if not np.issubdtype(coords.dtype, np.number):
                results["status"] = "fail"
                results["errors"].append(
                    "Spatial coordinate array contains non-numeric values."
                )

            if np.all(coords == 0):
                results["errors"].append(
                    "Warning: all spatial coordinates are zero, which may indicate "
                    "a failed coordinate extraction."
                )

    except Exception as e:
        results["status"] = "fail"
        results["errors"].append(f"Failed to read or parse .h5ad file: {e}")

    results["summary"] = (
        f"PASS — {adata.n_obs} bins/beads × {adata.n_vars} genes."
        if results["status"] == "pass"
        else "FAIL — " + "; ".join(results["errors"])
    )
    return results