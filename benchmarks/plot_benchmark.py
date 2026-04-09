import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==========================================
# Data Initialization & Style Configuration
# ==========================================

dir = "/mnt/shared-storage-user/huyuling"

# Load the benchmark results (ensure the CSV filename matches your output)
df = pd.read_csv(f"{dir}/ST_Integration_Benchmark_Results.csv")

# Configure plotting style for academic publication
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['Arial']  # Standard font for scientific papers

# ==========================================
# Figure 1: Total Score Boxplot
# Purpose: Visualizes the overall performance distribution and variance.
# ==========================================
plt.figure(figsize=(8, 6))

# Generate the boxplot to show quartiles and medians
ax1 = sns.boxplot(
    x="Agent_Type", 
    y="Total_Score", 
    data=df, 
    width=0.5, 
    palette=["#4C72B0", "#DD8452"]
)

# Overlay a stripplot to display individual sample data points
sns.stripplot(
    x="Agent_Type", 
    y="Total_Score", 
    data=df, 
    color='black', 
    alpha=0.6, 
    jitter=True
)

# Formatting
plt.title("Total Integration Score: Multi-Agent vs ReAct", fontsize=16, fontweight='bold')
plt.ylabel("Total Score (0-100)", fontsize=14)
plt.xlabel("Agent Architecture", fontsize=14)
plt.ylim(0, 105)
plt.tight_layout()

# Export
plt.savefig(f"{dir}/Fig1_Total_Score_Boxplot.png", dpi=300)
print("✅ Figure 1 generated successfully: Fig1_Total_Score_Boxplot.png")

# ==========================================
# Figure 2: Sample-by-Sample Bar Chart
# Purpose: Highlights performance consistency across individual biological samples.
# ==========================================
plt.figure(figsize=(12, 6))

# Ensure Sample IDs are treated as categorical strings
df['Sample_ID'] = df['Sample_ID'].astype(str) 

# Generate paired bar chart
sns.barplot(
    x="Sample_ID", 
    y="Total_Score", 
    hue="Agent_Type", 
    data=df, 
    palette=["#4C72B0", "#DD8452"]
)

# Formatting
plt.title("Performance Comparison Across Spatial Samples", fontsize=16, fontweight='bold')
plt.ylabel("Total Score", fontsize=14)
plt.xlabel("DLPFC Sample ID", fontsize=14)
plt.legend(title="Agent Type", loc='upper right')
plt.ylim(0, 105)
plt.tight_layout()

# Export
plt.savefig(f"{dir}/Fig2_Sample_by_Sample_Bar.png", dpi=300)
print("✅ Figure 2 generated successfully: Fig2_Sample_by_Sample_Bar.png")

# ==========================================
# Figure 3: Sub-Metric Performance Breakdown
# Purpose: Identifies specific architectural strengths (e.g., handling image data).
# ==========================================

# Define the specific scoring columns to analyze
score_cols = [
    'base_dimension_match', 'base_matrix_health', 'base_index_uniqueness',
    'st_obsm_spatial', 'st_uns_spatial_structure', 'st_uns_images', 
    'st_uns_scalefactors', 'fidelity_barcode_intissue', 'fidelity_metadata_retained'
]

# Calculate the mean score for each sub-metric, grouped by Agent Type
mean_scores = df.groupby('Agent_Type')[score_cols].mean().reset_index()

# Reshape the DataFrame from wide to long format for Seaborn plotting
melted_df = pd.melt(
    mean_scores, 
    id_vars=['Agent_Type'], 
    value_vars=score_cols, 
    var_name='Sub_Metric', 
    value_name='Average_Score'
)

# Map raw column names to clean, readable labels for the X-axis
metric_names_map = {
    'base_dimension_match': 'Dimensions',
    'base_matrix_health': 'Matrix Health',
    'base_index_uniqueness': 'Unique Index',
    'st_obsm_spatial': 'Spatial Coords',
    'st_uns_spatial_structure': 'Dict Structure',
    'st_uns_images': 'Image Data',
    'st_uns_scalefactors': 'Scale Factors',
    'fidelity_barcode_intissue': 'Barcode Align',
    'fidelity_metadata_retained': 'Metadata Keep'
}
melted_df['Sub_Metric'] = melted_df['Sub_Metric'].map(metric_names_map)

# Generate grouped bar chart
plt.figure(figsize=(14, 6))
sns.barplot(
    x="Sub_Metric", 
    y="Average_Score", 
    hue="Agent_Type", 
    data=melted_df, 
    palette=["#4C72B0", "#DD8452"]
)

# Formatting
plt.title("Average Score Breakdown by Sub-Metrics", fontsize=16, fontweight='bold')
plt.ylabel("Average Points Earned", fontsize=14)
plt.xlabel("Evaluation Dimension", fontsize=14)
plt.xticks(rotation=45, ha='right')  # Rotate labels to prevent overlapping
plt.legend(title="Agent Type")
plt.tight_layout()

# Export
plt.savefig(f"{dir}/Fig3_SubMetrics_Breakdown.png", dpi=300)
print("✅ Figure 3 generated successfully: Fig3_SubMetrics_Breakdown.png")