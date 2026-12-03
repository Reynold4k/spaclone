\name{spacloneVersion}
\alias{spacloneVersion}
\title{Query the installed Python spaclone version}
\usage{
spacloneVersion()
}
\value{
A length-one character vector containing the installed \code{spaclone} version
string inside the managed \code{basilisk} Python environment.
}
\description{
Returns the version string of the \code{spaclone} Python package installed
inside the package-managed \code{basilisk} environment.
}
\examples{
if (interactive()) {
    spacloneVersion()
}
}
