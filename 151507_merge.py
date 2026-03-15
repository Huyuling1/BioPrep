import scanpy as sc

# 你的样本路径
data_dir = "/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC/151507"

# 直接读取 Visium 数据
adata = sc.read_visium(
    path=data_dir,
    count_file="raw_feature_bc_matrix.h5"
)

# 保存为 h5ad
adata.write("/mnt/shared-storage-user/ai4sdata2-share/raojiyong/data/SC_data/DLPFC_merged_v2/DLPFC_151507.h5ad")

print(adata)
