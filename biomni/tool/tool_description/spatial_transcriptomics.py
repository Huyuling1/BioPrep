description = [
    {
        "description": "Validate an assembled single-cell RNA-seq h5ad file. Checks file readability, non-zero dimensions, obs/var index sanity, and absence of NaN values in the expression matrix.",
        "name": "eval_single_cell_integration",
        "optional_parameters": [],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the assembled single-cell .h5ad file to validate",
                "name": "h5ad_path",
                "type": "str",
            },
        ],
    },
    {
        "description": "Validate an assembled image-based spatial transcriptomics h5ad file (e.g., 10x Visium). Checks non-zero dimensions, spatial coordinate array shape, and presence of image data and scale factors in uns['spatial'].",
        "name": "eval_image_based_integration",
        "optional_parameters": [],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the assembled image-based spatial transcriptomics .h5ad file to validate",
                "name": "h5ad_path",
                "type": "str",
            },
        ],
    },
    {
        "description": "Validate an assembled sequence-based spatial transcriptomics h5ad file (e.g., Stereo-seq, Slide-seq). Checks non-zero dimensions, absence of NaN and negative values in the expression matrix, and validity of the spatial coordinate array.",
        "name": "eval_sequence_based_integration",
        "optional_parameters": [],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the assembled sequence-based spatial transcriptomics .h5ad file to validate",
                "name": "h5ad_path",
                "type": "str",
            },
        ],
    },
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
