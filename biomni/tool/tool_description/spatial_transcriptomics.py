description = [
    {
        "description": "Evaluate spatial transcriptomics data to identify spatial patterns and relationships in gene expression",
        "name": "evaluate_spatial_transcriptomics",
        "optional_parameters": [
            {
                "default": "Ground_Truth",
                "description": "Ground truth column name",
                "name": "ground_truth_col",
                "type": "str",
            },
            {
                "default": 7,
                "description": "Number of clusters for KMeans",
                "name": "n_clusters",
                "type": "int",
            },
            {
                "default": 500,
                "description": "Number of training epochs for STAGATE",
                "name": "n_epochs",
                "type": "int",
            },
            {
                "default": 150,
                "description": "Radius cutoff parameter for building spatial neighbor graph",
                "name": "rad_cutoff",
                "type": "int",
            },
            {
                "default": 2025,
                "description": "Random state for KMeans initialization (reproducibility)",
                "name": "random_state",
                "type": "int",
            },
            {
                "default": 20,
                "description": "Number of initializations for KMeans",
                "name": "n_init",
                "type": "int",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to AnnData (.h5ad) file containing spatial transcriptomics data",
                "name": "data_path",
                "type": "str",
            },
        ],
    },
]
