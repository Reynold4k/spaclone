\name{spacloneReadSpatialVDJ}
\alias{spacloneReadSpatialVDJ}
\title{Read a Spatial VDJ dataset into a Bioconductor SpatialExperiment}
\usage{
spacloneReadSpatialVDJ(
  gex_path,
  clonotypes_path,
  count_matrix_path,
  count_type = c("umis", "reads"),
  loci = NULL
)
}
\arguments{
\item{gex_path}{Character scalar path to a Space Ranger \code{outs/} folder
or \code{.h5ad} file.}

\item{clonotypes_path}{Character scalar path to the MiXCR clonotype table.}

\item{count_matrix_path}{Character scalar path to the wide count matrix.}

\item{count_type}{Character scalar, either \code{"umis"} or \code{"reads"}.}

\item{loci}{Optional character vector of loci to keep, or \code{NULL}.}
}
\value{
A \link[SpatialExperiment]{SpatialExperiment} object with spatial coordinates
in micrometres and \code{metadata(spe)$spaclone_air} holding the paired
receptor \link[S4Vectors]{DataFrame}.
}
\description{
Wraps \code{spaclone.io.read_spatial_vdj()} for paired MiXCR clonotype tables
and wide UMI/read count matrices (LR PacBio HiFi or SR Illumina).
}
\examples{
if (interactive()) {
    spe <- spacloneReadSpatialVDJ(
        "V10T03-276_D1/outs",
        "section16-clonotypes.tsv",
        "section16-umi-count.tsv"
    )
    spe
}
}
