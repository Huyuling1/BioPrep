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

def evaluate_spatial_transcriptomics(data_path, ground_truth_col="Ground_Truth", n_clusters=7, n_epochs=500, rad_cutoff=150, random_state=2025, n_init=20):
    steps = []
    adata = sc.read(data_path)
    steps.append(f"Loaded data from {data_path} with {adata.n_obs} cells and {adata.n_vars} genes.")
    
    # with h5py.File(data_path, "a") as f:
    #     if "/uns/log1p" in f:
    #         del f["/uns/log1p"]
    
    STAGATE_pyG.Cal_Spatial_Net(adata, rad_cutoff=rad_cutoff)
    STAGATE_pyG.Stats_Spatial_Net(adata)
    adata = STAGATE_pyG.train_STAGATE(adata, n_epochs=n_epochs)
    
    sc.pp.neighbors(adata, use_rep='STAGATE')
    sc.tl.umap(adata)
    
    estimator = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    adata.obs['kmeans'] = estimator.fit(adata.obsm['STAGATE']).labels_
    adata.obs['kmeans'] = adata.obs['kmeans'].astype('int')
    adata.obs['kmeans'] = adata.obs['kmeans'].astype('category')
    
    # Calculate ARI
    obs_df = adata.obs.dropna(subset=['kmeans',ground_truth_col])
    ARI = adjusted_rand_score(obs_df['kmeans'], obs_df[ground_truth_col])
    # print('Adjusted rand index = %.4f' % ARI)
    steps.append(f"Calculated Adjusted Rand Index (ARI): {ARI:.4f}")
    
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.rcParams["figure.figsize"] = (3, 3)
    sc.pl.umap(adata, color=['kmeans', ground_truth_col], title=['STAGATE (ARI=%.2f)'%ARI, ground_truth_col], return_fig=True)
    plt.savefig(f"figs/umap_stagate_{ts}.png", dpi=300, bbox_inches="tight")
    plt.close()
    steps.append(f"UMAP plot saved to figs/umap_stagate_{ts}.png")

    return "\n".join(steps)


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


def eval_single_cell_integration(h5ad_path: str) -> dict:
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


def eval_image_based_integration(h5ad_path: str) -> dict:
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


def eval_sequence_based_integration(h5ad_path: str) -> dict:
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