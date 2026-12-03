# spacloneR 0.99.0

* Initial Bioconductor submission wrapping `spaclone` v1.3.0 via `basilisk`.
* Added `spacloneRun()` for end-to-end spatial location-trust testing from
  paired GEX + AIRR files.
* Added `spaclonePreprocessLongRead()` for chemistry-adaptive long-read
  BCR/TCR preprocessing (`"r2c2"`, `"ont"`, `"pacbio_hifi"`).
* Added `spacloneReadSpatialVDJ()` returning a `SpatialExperiment` with paired
  receptor metadata (`metadata(spe)$spaclone_air`).
* Added `spacloneFromSpatialExperiment()` bridging in-memory Bioconductor
  `SpatialExperiment` objects to `spaclone.run()`.
