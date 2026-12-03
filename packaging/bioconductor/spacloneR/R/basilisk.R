#' @importFrom basilisk BasiliskEnvironment
spaclone_env <- BasiliskEnvironment(
    envname = "spaclone_env",
    pkgname = "spacloneR",
    packages = c(
        "python==3.11.11",
        "numpy==2.1.3",
        "pandas==2.2.3",
        "scipy==1.14.1",
        "scikit-learn==1.5.2",
        "matplotlib-base==3.9.2",
        "h5py==3.12.1",
        "pyarrow==17.0.0",
        "python-igraph==0.11.6"
    ),
    pip = c(
        "anndata==0.10.9",
        "scanpy==1.10.3",
        "spaclone==1.3.0"
    )
)
