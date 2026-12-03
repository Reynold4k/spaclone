\name{spacloneFromSpatialExperiment}
\alias{spacloneFromSpatialExperiment}
\title{Run spaclone directly on a Bioconductor SpatialExperiment}
\usage{
spacloneFromSpatialExperiment(
  spe,
  air,
  assay_name = NULL,
  species = c("mouse", "human"),
  cell_type_key = "auto",
  n_perm = 200L,
  seed = 0L
)
}
\arguments{
\item{spe}{A \link[SpatialExperiment]{SpatialExperiment} object with
coordinates in micrometres (\code{spatialCoords(spe)}).}

\item{air}{A \code{data.frame} or \link[S4Vectors]{DataFrame} with spatial
receptor records.}

\item{assay_name}{Character scalar naming the assay in \code{spe} to export,
or \code{NULL} to default to \code{"counts"} or the first assay.}

\item{species}{Character scalar, either \code{"mouse"} or \code{"human"}.}

\item{cell_type_key}{Character scalar naming a \code{colData(spe)} column or
\code{"auto"}.}

\item{n_perm}{Positive integer minimum number of Monte-Carlo permutations.}

\item{seed}{Integer random seed for reproducibility.}
}
\value{
A named list containing \code{verdict}, \code{verdict_molecule},
\code{verdict_clone}, \code{tests} (\code{data.frame}), and \code{methods}.
}
\description{
Bridges an in-memory \link[SpatialExperiment]{SpatialExperiment} paired with
an R receptor table directly into \code{spaclone.run()}.
}
\examples{
if (interactive()) {
    res <- spacloneFromSpatialExperiment(spe, air_df, species = "human")
    res$verdict
}
}
