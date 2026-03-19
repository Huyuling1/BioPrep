description = [
    {
        "description": "Validate an assembled single-cell RNA-seq h5ad file. Checks file readability, non-zero dimensions, obs/var index sanity, and absence of NaN values in the expression matrix.",
        "name": "evaluate_single_cell_integration",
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
        "name": "evaluate_image_based_integration",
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
        "name": "evaluate_sequence_based_integration",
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
        "description": "Evaluate the quality of single-cell or spatial transcriptomics data preprocessing via the STAGATE spatial graph clustering task. It calculates the Adjusted Rand Index (ARI) against ground truth labels. Returns a dictionary with status, ARI score, and execution logs.",
        "name": "evaluate_preprocessing_via_stagateclustering",
        "optional_parameters": [
            {
                "default": "Ground_Truth",
                "description": "Column name in adata.obs containing the true clustering labels.",
                "name": "ground_truth_col",
                "type": "str"
            },
            {
                "default": 7,
                "description": "Target number of clusters for KMeans.",
                "name": "n_clusters",
                "type": "int"
            },
            {
                "default": 500,
                "description": "Number of training epochs for the STAGATE model.",
                "name": "n_epochs",
                "type": "int"
            },
            {
                "default": 150,
                "description": "Radius cutoff parameter for building the spatial network in STAGATE.",
                "name": "rad_cutoff",
                "type": "int"
            },
            {
                "default": 2025,
                "description": "Random seed for KMeans initialization to ensure reproducibility.",
                "name": "random_state",
                "type": "int"
            },
            {
                "default": 20,
                "description": "Number of times the KMeans algorithm will be run with different centroid seeds.",
                "name": "n_init",
                "type": "int"
            },
            {
                "default": 0.3,
                "description": "The minimum ARI score required to consider the preprocessing successful. If the calculated ARI is below this threshold, the evaluation will return a 'fail' status.",
                "name": "ari_threshold",
                "type": "float"
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the preprocessed AnnData (.h5ad) file to be evaluated.",
                "name": "data_path",
                "type": "str"
            }
        
        ]
    }
]
