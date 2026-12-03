\name{spacloneRun}
\alias{spacloneRun}
\title{Run spaclone location-trust tests on paired spatial GEX and receptor files}
\usage{
spacloneRun(
  gex_path,
  airr_path = NULL,
  species = c("mouse", "human"),
  cell_type_key = "auto",
  n_perm = 200L,
  seed = 0L
)
}
\arguments{
\item{gex_path}{Character scalar path to a spatial GEX file or folder.}

\item{airr_path}{Character scalar path to a receptor table, or \code{NULL}
when \code{gex_path} is a self-contained cell-call \code{.h5ad}.}

\item{species}{Character scalar, either \code{"mouse"} or \code{"human"}.}

\item{cell_type_key}{Character scalar specifying the cell-type column
(\code{"auto"} detects unambiguous columns automatically).}

\item{n_perm}{Positive integer minimum number of Monte-Carlo permutations.}

\item{seed}{Integer random seed for reproducibility.}
}
\value{
A named list with elements \code{verdict}, \code{verdict_molecule},
\code{verdict_clone}, \code{tests} (\code{data.frame}), and \code{methods}.
}
\description{
Reads a spatial transcriptome source and paired BCR/TCR receptor table and
runs \code{spaclone.run()} inside the managed \code{basilisk} Python
environment.
}
\examples{
if (interactive()) {
    res <- spacloneRun("outs/", "filtered_contig_annotations.csv",
        species = "human", n_perm = 99L)
    res$verdict
}
}
