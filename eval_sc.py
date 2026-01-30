import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import STAGATE_pyG
adata=sc.read('/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC151676_process_20251230_2334.h5ad')
STAGATE_pyG.Cal_Spatial_Net(adata, rad_cutoff=150)
STAGATE_pyG.Stats_Spatial_Net(adata)
adata = STAGATE_pyG.train_STAGATE(adata,n_epochs=500)
sc.pp.neighbors(adata, use_rep='STAGATE')
sc.tl.umap(adata)

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
estimator = KMeans(n_clusters=7, random_state=42)
adata.obs['kmeans'] = estimator.fit(adata.obsm['STAGATE']).labels_
adata.obs['kmeans'] = adata.obs['kmeans'].astype('int')
adata.obs['kmeans'] = adata.obs['kmeans'].astype('category')

# 计算 ARI
obs_df = adata.obs.dropna()
ARI = adjusted_rand_score(obs_df['kmeans'], obs_df['Ground_Truth'])
print('Adjusted rand index = %.4f' % ARI)

#可视化
plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.umap(adata, color=["kmeans", "Ground_Truth"], title=['STAGATE (ARI=%.2f)'%ARI, "Ground_Truth"])
plt.savefig("figs/umap_stagate_test_v2.png", dpi=300, bbox_inches="tight")
plt.close()