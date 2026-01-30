import datetime
import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import STAGATE_pyG
import h5py

# adata=sc.read('/home/bingxing2/ailab/raojiyong/datasets/DLPFC151676_process_20250928_1907.h5ad')
path = '/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC151676_process_20260106_1157.h5ad'

adata = sc.read(path)        
STAGATE_pyG.Cal_Spatial_Net(adata, rad_cutoff=150)
STAGATE_pyG.Stats_Spatial_Net(adata)
adata = STAGATE_pyG.train_STAGATE(adata,n_epochs=500)
sc.pp.neighbors(adata, use_rep='STAGATE')
sc.tl.umap(adata)

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
estimator = KMeans(n_clusters=7,random_state=2025,n_init=20)
adata.obs['kmeans'] = estimator.fit(adata.obsm['STAGATE']).labels_
adata.obs['kmeans'] = adata.obs['kmeans'].astype('int')
adata.obs['kmeans'] = adata.obs['kmeans'].astype('category')

# 计算 ARI
obs_df = adata.obs.dropna()
ARI = adjusted_rand_score(obs_df['kmeans'], obs_df['Ground_Truth'])
print('Adjusted rand index = %.4f' % ARI)
ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.umap(adata, color=["kmeans", "Ground_Truth"], title=['STAGATE (ARI=%.2f)'%ARI, "Ground_Truth"])
plt.savefig(f"figs/umap_stagate_{ts}.png", dpi=300, bbox_inches="tight")
plt.close()
