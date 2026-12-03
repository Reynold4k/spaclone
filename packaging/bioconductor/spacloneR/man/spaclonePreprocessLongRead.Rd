\name{spaclonePreprocessLongRead}
\alias{spaclonePreprocessLongRead}
\title{Chemistry-adaptive long-read BCR/TCR preprocessing via spaclone}
\usage{
spaclonePreprocessLongRead(
  receptors_path,
  technology = c("auto", "r2c2", "ont", "pacbio_hifi"),
  min_v_aligned_nt = 100L,
  mask_snps = TRUE
)
}
\arguments{
\item{receptors_path}{Character scalar path to a MiXCR or AIRR receptor file.}

\item{technology}{Character scalar preset: \code{"auto"}, \code{"r2c2"},
\code{"ont"}, or \code{"pacbio_hifi"}.}

\item{min_v_aligned_nt}{Positive integer minimum aligned V-region length.}

\item{mask_snps}{Logical scalar; discover and mask empirical germline SNPs.}
}
\value{
A named list with elements \code{air} (\code{data.frame}), \code{snps}
(\code{data.frame}), \code{report} (\code{data.frame}), and \code{params}.
}
\description{
Runs \code{spaclone.pp.preprocess_long_read()} on a MiXCR or AIRR long-read
receptor table (R2C2 ONT, unpolished 1D ONT, or PacBio HiFi CCS).
}
\examples{
if (interactive()) {
    lr <- spaclonePreprocessLongRead("mg_thymus_slice2_reads.tsv.gz",
        technology = "ont", min_v_aligned_nt = 100L)
    lr$report
}
}
