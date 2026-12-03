#' Query the installed Python spaclone version
#'
#' Returns the version string of the \code{spaclone} Python package installed
#' inside the package-managed \code{basilisk} environment.
#'
#' @return A length-one character vector containing the \code{spaclone} version.
#'
#' @examples
#' if (interactive()) {
#'     spacloneVersion()
#' }
#'
#' @importFrom basilisk basiliskRun
#' @importFrom reticulate import
#' @export
spacloneVersion <- function() {
    basiliskRun(env = spaclone_env, fun = function() {
        spc <- import("spaclone")
        as.character(spc$`__version__`)
    })
}

#' Run spaclone location-trust tests on paired spatial GEX and receptor files
#'
#' Reads a spatial transcriptome source (Space Ranger, Visium HD, Xenium,
#' Stereo-seq, Slide-seq, or \code{.h5ad}) and a paired BCR/TCR receptor table
#' (AIRR TSV/CSV, 10x Cell Ranger V(D)J, MiXCR, TRUST4, SIRUP, SPTCR-seq, or
#' AIR-SPACE) and runs \code{spaclone.run()} inside the managed \code{basilisk}
#' Python environment.
#'
#' @param gex_path Character scalar path to a spatial GEX file or folder.
#' @param airr_path Character scalar path to a receptor table (or \code{NULL}
#'   when \code{gex_path} is a self-contained cell-call \code{.h5ad}).
#' @param species Character scalar, either \code{"mouse"} or \code{"human"}.
#' @param cell_type_key Character scalar specifying the cell-type column
#'   (\code{"auto"} detects unambiguous columns automatically).
#' @param n_perm Positive integer minimum number of Monte-Carlo permutations.
#' @param seed Integer random seed for reproducibility.
#'
#' @return A named list with elements:
#' \describe{
#'   \item{verdict}{Overall location-trust verdict string.}
#'   \item{verdict_molecule}{Molecule-level verdict string.}
#'   \item{verdict_clone}{Clone-level verdict string.}
#'   \item{tests}{A \code{data.frame} with one row per test and locus.}
#'   \item{methods}{Auto-generated methods paragraph string.}
#' }
#'
#' @examples
#' if (interactive()) {
#'     res <- spacloneRun("outs/", "filtered_contig_annotations.csv",
#'         species = "human", n_perm = 99L)
#'     res$verdict
#' }
#'
#' @importFrom basilisk basiliskRun
#' @importFrom reticulate import py_to_r
#' @export
spacloneRun <- function(
    gex_path,
    airr_path = NULL,
    species = c("mouse", "human"),
    cell_type_key = "auto",
    n_perm = 200L,
    seed = 0L
) {
    species <- match.arg(species)
    if (!is.character(gex_path) || length(gex_path) != 1L || !nzchar(gex_path)) {
        stop("'gex_path' must be a non-empty character scalar.")
    }
    if (!is.null(airr_path) &&
        (!is.character(airr_path) || length(airr_path) != 1L)) {
        stop("'airr_path' must be NULL or a character scalar.")
    }
    n_perm <- as.integer(n_perm)
    seed <- as.integer(seed)
    if (is.na(n_perm) || n_perm < 1L) {
        stop("'n_perm' must be a positive integer.")
    }
    basiliskRun(
        env = spaclone_env,
        fun = function(gex_path, airr_path, species, cell_type_key,
                       n_perm, seed) {
            spc <- import("spaclone")
            data <- if (is.null(airr_path)) {
                spc$read(gex_path)
            } else {
                spc$read(gex_path, airr_path)
            }
            rep <- spc$run(
                data,
                species = species,
                cell_type_key = cell_type_key,
                n_perm = n_perm,
                rng = seed
            )
            list(
                verdict = as.character(rep$verdict),
                verdict_molecule = as.character(rep$verdict_molecule),
                verdict_clone = as.character(rep$verdict_clone),
                tests = py_to_r(rep$tests()),
                methods = as.character(rep$methods())
            )
        },
        gex_path = gex_path,
        airr_path = airr_path,
        species = species,
        cell_type_key = cell_type_key,
        n_perm = n_perm,
        seed = seed
    )
}

#' Chemistry-adaptive long-read BCR/TCR preprocessing via spaclone
#'
#' Runs \code{spaclone.pp.preprocess_long_read()} on a MiXCR or AIRR long-read
#' receptor table (R2C2 ONT, unpolished 1D ONT, or PacBio HiFi CCS), performing
#' full-V(D)J productivity checking, UMI/two-stage consensus, homopolymer indel
#' and chimera flagging, and coverage-aware empirical germline SNP masking.
#'
#' @param receptors_path Character scalar path to a MiXCR or AIRR receptor file.
#' @param technology Character scalar preset: \code{"auto"}, \code{"r2c2"},
#'   \code{"ont"}, or \code{"pacbio_hifi"}.
#' @param min_v_aligned_nt Positive integer minimum aligned V-region length.
#' @param mask_snps Logical scalar; discover and mask empirical germline SNPs.
#'
#' @return A named list with elements \code{air} (\code{data.frame} of cleaned
#'   molecules with \code{lr_pass_clone}, \code{lr_pass_shm}, and
#'   \code{lr_pass_lineage} flags), \code{snps} (\code{data.frame}),
#'   \code{report} (\code{data.frame}), and \code{params} (named list).
#'
#' @examples
#' if (interactive()) {
#'     lr <- spaclonePreprocessLongRead("mg_thymus_slice2_reads.tsv.gz",
#'         technology = "ont", min_v_aligned_nt = 100L)
#'     lr$report
#' }
#'
#' @importFrom basilisk basiliskRun
#' @importFrom reticulate import py_to_r
#' @export
spaclonePreprocessLongRead <- function(
    receptors_path,
    technology = c("auto", "r2c2", "ont", "pacbio_hifi"),
    min_v_aligned_nt = 100L,
    mask_snps = TRUE
) {
    technology <- match.arg(technology)
    if (!is.character(receptors_path) || length(receptors_path) != 1L ||
        !nzchar(receptors_path)) {
        stop("'receptors_path' must be a non-empty character scalar.")
    }
    min_v_aligned_nt <- as.integer(min_v_aligned_nt)
    if (is.na(min_v_aligned_nt) || min_v_aligned_nt < 1L) {
        stop("'min_v_aligned_nt' must be a positive integer.")
    }
    if (!is.logical(mask_snps) || length(mask_snps) != 1L || is.na(mask_snps)) {
        stop("'mask_snps' must be TRUE or FALSE.")
    }
    basiliskRun(
        env = spaclone_env,
        fun = function(receptors_path, technology, min_v_aligned_nt,
                       mask_snps) {
            spc <- import("spaclone")
            raw <- spc$io$read_receptors(receptors_path)
            res <- spc$pp$preprocess_long_read(
                raw,
                technology = technology,
                min_v_aligned_nt = min_v_aligned_nt,
                mask_snps = mask_snps
            )
            list(
                air = py_to_r(res$air),
                snps = py_to_r(res$snps),
                report = py_to_r(res$report),
                params = py_to_r(res$params)
            )
        },
        receptors_path = receptors_path,
        technology = technology,
        min_v_aligned_nt = min_v_aligned_nt,
        mask_snps = mask_snps
    )
}

#' Read a Spatial VDJ dataset into a Bioconductor SpatialExperiment
#'
#' Wraps \code{spaclone.io.read_spatial_vdj()} for paired MiXCR clonotype
#' tables and wide UMI/read count matrices (LR PacBio HiFi or SR Illumina),
#' returning a \link[SpatialExperiment]{SpatialExperiment} whose
#' \code{metadata(spe)$spaclone_air} holds the paired receptor
#' \link[S4Vectors]{DataFrame}.
#'
#' @param gex_path Character scalar path to a Space Ranger \code{outs/} folder
#'   or \code{.h5ad} file.
#' @param clonotypes_path Character scalar path to the MiXCR clonotype table.
#' @param count_matrix_path Character scalar path to the wide count matrix.
#' @param count_type Character scalar, either \code{"umis"} or \code{"reads"}.
#' @param loci Optional character vector of loci to keep (e.g. \code{c("IGH",
#'   "TRB")}), or \code{NULL} to keep all loci.
#'
#' @return A \link[SpatialExperiment]{SpatialExperiment} with spatial
#'   coordinates in micrometres and \code{metadata(spe)$spaclone_air} holding
#'   the paired receptor \link[S4Vectors]{DataFrame}.
#'
#' @examples
#' if (interactive()) {
#'     spe <- spacloneReadSpatialVDJ(
#'         "V10T03-276_D1/outs",
#'         "section16-clonotypes.tsv",
#'         "section16-umi-count.tsv"
#'     )
#'     spe
#' }
#'
#' @importFrom basilisk basiliskRun
#' @importFrom reticulate import py_to_r
#' @importFrom S4Vectors DataFrame
#' @importFrom SpatialExperiment SpatialExperiment
#' @export
spacloneReadSpatialVDJ <- function(
    gex_path,
    clonotypes_path,
    count_matrix_path,
    count_type = c("umis", "reads"),
    loci = NULL
) {
    count_type <- match.arg(count_type)
    for (nm in c("gex_path", "clonotypes_path", "count_matrix_path")) {
        val <- get(nm)
        if (!is.character(val) || length(val) != 1L || !nzchar(val)) {
            stop(sprintf("'%s' must be a non-empty character scalar.", nm))
        }
    }
    out <- basiliskRun(
        env = spaclone_env,
        fun = function(gex_path, clonotypes_path, count_matrix_path,
                       count_type, loci) {
            spc <- import("spaclone")
            sa <- spc$io$read_spatial_vdj(
                gex_path,
                clonotypes_path,
                count_matrix_path,
                count_type = count_type,
                loci = loci
            )
            gex <- sa$gex
            coords <- py_to_r(gex$obsm[["spatial"]])
            colnames(coords) <- c("x_um", "y_um")
            list(
                obs = py_to_r(gex$obs),
                var = py_to_r(gex$var),
                coords = coords,
                air = py_to_r(sa$air),
                meta = py_to_r(sa$meta)
            )
        },
        gex_path = gex_path,
        clonotypes_path = clonotypes_path,
        count_matrix_path = count_matrix_path,
        count_type = count_type,
        loci = loci
    )
    n_obs <- nrow(out$obs)
    n_var <- nrow(out$var)
    empty_counts <- matrix(0, nrow = n_var, ncol = n_obs,
        dimnames = list(rownames(out$var), rownames(out$obs)))
    SpatialExperiment(
        assays = list(counts = empty_counts),
        colData = DataFrame(out$obs),
        rowData = DataFrame(out$var),
        spatialCoords = out$coords,
        metadata = list(
            spaclone_air = DataFrame(out$air),
            spaclone_meta = out$meta
        )
    )
}

#' Run spaclone directly on a Bioconductor SpatialExperiment
#'
#' Bridges an in-memory \link[SpatialExperiment]{SpatialExperiment} (expression
#' counts, \code{colData}, and \code{spatialCoords} in micrometres) paired with
#' an R receptor table (\code{data.frame} or \code{DataFrame}) directly into
#' \code{spaclone.run()}.
#'
#' @param spe A \link[SpatialExperiment]{SpatialExperiment} object with
#'   coordinates in micrometres (\code{spatialCoords(spe)}).
#' @param air A \code{data.frame} or \link[S4Vectors]{DataFrame} with spatial
#'   receptor records containing at least \code{cell_id} (or \code{spot_id}),
#'   \code{locus}, \code{v_call}, and \code{junction_aa} / \code{clone_id}.
#' @param assay_name Character scalar naming the assay in \code{spe} to export
#'   (defaults to \code{"counts"} if present, else the first assay).
#' @param species Character scalar, either \code{"mouse"} or \code{"human"}.
#' @param cell_type_key Character scalar naming a \code{colData(spe)} column or
#'   \code{"auto"}.
#' @param n_perm Positive integer minimum number of Monte-Carlo permutations.
#' @param seed Integer random seed for reproducibility.
#'
#' @return A named list containing \code{verdict}, \code{verdict_molecule},
#'   \code{verdict_clone}, \code{tests}, and \code{methods}.
#'
#' @examples
#' if (interactive()) {
#'     res <- spacloneFromSpatialExperiment(spe, air_df, species = "human")
#'     res$verdict
#' }
#'
#' @importFrom basilisk basiliskRun
#' @importFrom methods is
#' @importFrom reticulate import py_to_r r_to_py
#' @importFrom SpatialExperiment spatialCoords
#' @importFrom SummarizedExperiment assay assayNames colData rowData
#' @export
spacloneFromSpatialExperiment <- function(
    spe,
    air,
    assay_name = NULL,
    species = c("mouse", "human"),
    cell_type_key = "auto",
    n_perm = 200L,
    seed = 0L
) {
    species <- match.arg(species)
    if (!is(spe, "SpatialExperiment")) {
        stop("'spe' must be a SpatialExperiment object.")
    }
    air_df <- as.data.frame(air)
    if (nrow(air_df) == 0L) {
        stop("'air' must contain at least one receptor record.")
    }
    anames <- assayNames(spe)
    if (is.null(assay_name)) {
        assay_name <- if ("counts" %in% anames) "counts" else anames[[1L]]
    }
    mat <- t(as.matrix(assay(spe, assay_name)))
    obs_df <- as.data.frame(colData(spe))
    var_df <- as.data.frame(rowData(spe))
    coords <- as.matrix(spatialCoords(spe))
    obs_names <- colnames(spe)
    var_names <- rownames(spe)

    basiliskRun(
        env = spaclone_env,
        fun = function(mat, obs_df, var_df, coords, obs_names, var_names,
                       air_df, species, cell_type_key, n_perm, seed) {
            ad <- import("anndata")
            np <- import("numpy")
            pd <- import("pandas")
            spc <- import("spaclone")

            obs <- pd$DataFrame(r_to_py(obs_df))
            obs$index <- pd$Index(r_to_py(obs_names), dtype = "str")
            var <- pd$DataFrame(r_to_py(var_df))
            var$index <- pd$Index(r_to_py(var_names), dtype = "str")
            gex <- ad$AnnData(
                X = np$asarray(r_to_py(mat), dtype = np$float32),
                obs = obs,
                var = var
            )
            gex$obsm[["spatial"]] <- np$asarray(r_to_py(coords),
                dtype = np$float64)
            gex$uns[["spaclone_unit"]] <- list(
                um_per_unit = 1.0,
                rule = "SpatialExperiment spatialCoords in um"
            )
            air_py <- pd$DataFrame(r_to_py(air_df))
            sa <- spc$read(gex, air_py)
            rep <- spc$run(
                sa,
                species = species,
                cell_type_key = cell_type_key,
                n_perm = as.integer(n_perm),
                rng = as.integer(seed)
            )
            list(
                verdict = as.character(rep$verdict),
                verdict_molecule = as.character(rep$verdict_molecule),
                verdict_clone = as.character(rep$verdict_clone),
                tests = py_to_r(rep$tests()),
                methods = as.character(rep$methods())
            )
        },
        mat = mat,
        obs_df = obs_df,
        var_df = var_df,
        coords = coords,
        obs_names = obs_names,
        var_names = var_names,
        air_df = air_df,
        species = species,
        cell_type_key = cell_type_key,
        n_perm = as.integer(n_perm),
        seed = as.integer(seed)
    )
}
