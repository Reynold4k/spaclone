# spacloneR

Bioconductor (`basilisk`) R wrapper for [`spaclone`](https://github.com/Reynold4k/spaclone)
(v1.3.0), providing calibrated spatial location-trust tests, short-read and
long-read BCR/TCR preprocessing (`r2c2`, `ont`, `pacbio_hifi`), and
`SpatialExperiment` interoperability.

## Installation (development)

```r
if (!requireNamespace("BiocManager", quietly = TRUE)) {
    install.packages("BiocManager")
}
BiocManager::install("basilisk")
BiocManager::install("SpatialExperiment")
```

## Quick example

```r
library(spacloneR)
spacloneVersion()

# Run spatial location-trust tests on paired Visium/Curio + AIRR files
res <- spacloneRun(
    gex_path = "outs/",
    airr_path = "filtered_contig_annotations.csv",
    species = "human"
)
res$verdict
res$tests
```

## Submitting to Bioconductor

See `packaging/PUBLISHING.md` in the parent `spaclone` repository for the exact
`bioconductor_docker:devel` `R CMD check` and `BiocCheck` commands required
before opening a `Bioconductor/Contributions` submission issue.
