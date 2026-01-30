import datetime
import pandas as pd
import numpy as np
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