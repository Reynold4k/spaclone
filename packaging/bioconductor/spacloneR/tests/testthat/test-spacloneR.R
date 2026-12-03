test_that("argument validation rejects malformed inputs", {
    expect_error(spacloneRun("", "airr.tsv"), "gex_path")
    expect_error(spacloneRun("gex.h5ad", "airr.tsv", n_perm = 0L), "n_perm")
    expect_error(
        spaclonePreprocessLongRead("", technology = "ont"),
        "receptors_path"
    )
    expect_error(
        spaclonePreprocessLongRead("reads.tsv", min_v_aligned_nt = 0L),
        "min_v_aligned_nt"
    )
    expect_error(
        spacloneFromSpatialExperiment(list(), data.frame(a = 1)),
        "SpatialExperiment"
    )
})

test_that("basilisk environment reports spaclone 1.3.0", {
    skip_on_cran()
    ver <- spacloneVersion()
    expect_true(is.character(ver) && length(ver) == 1L && nzchar(ver))
    expect_match(ver, "^1\\.3\\.")
})
