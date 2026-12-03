# Install

spaclone runs on Python 3.11, 3.12 and 3.13.

## One command

```bash
pip install "spaclone[full]"
```

This installs spaclone and every optional Python package it can work with: scirpy, squidpy, SpatialData, Dandelion,
CellRank, Change-O, Threadfin, OLGA, Leiden and the dataset downloader. For the core alone, leave out `[full]`:

```bash
pip install spaclone
```

The core runs all of spaclone's own analyses (readers, QC and filtering, the transcriptome, every location-trust test,
class switching, hypermutation, lineage trees, repertoire and concentration statistics, plots). The extras add the
bridges to other packages ([Working with established packages](ecosystem.md)).

Then ask spaclone what works:

```python
import spaclone

spaclone.check_install()   # every optional feature: yes / no / broken, and the command that enables it
spaclone.show_versions()   # versions of Python, spaclone, dependencies and external programs
```

A package that is installed but fails to import (for example sc-dandelion 0.5 with matplotlib 3.9 or newer) is
reported as `broken`, with its error. A script or notebook can start with
`spaclone.check_install(require=("datasets", "scirpy"))`: it checks only those extras and stops with an `ImportError`
that names what is missing and the `pip install "spaclone[...]"` command that adds it.

## With conda

spaclone is on [Bioconda](https://bioconda.github.io/recipes/spaclone/README.html). In a new environment:

```bash
conda create -n spaclone -c conda-forge -c bioconda spaclone
conda activate spaclone
```

`mamba` and `micromamba` take the same arguments, `python=3.12` after `spaclone` chooses the Python version, and
`conda install -c conda-forge -c bioconda spaclone` adds spaclone to the environment you are in. The Bioconda package
is the core. The extras come from pip in the same environment, for example `pip install "spaclone[full]"` (pip then
replaces a few of conda's packages, scanpy among them, with the versions the extras need). For IgBLAST, IgPhyML and
the R packages in one environment, see [below](#everything-with-igblast-and-r-conda).

## With R / Bioconductor (`spacloneR`)

Because Bioconductor distributes R packages, the repository includes a ready-to-submit R/`basilisk` wrapper package
(`packaging/bioconductor/spacloneR/`) bridging `SpatialExperiment` and `SingleCellExperiment` objects to `spaclone`
v1.3.0 (`spacloneRun`, `spaclonePreprocessLongRead`, `spacloneReadSpatialVDJ`, `spacloneFromSpatialExperiment`).
See `packaging/PUBLISHING.md` for the PyPI release, Bioconda recipe (`packaging/bioconda/meta.yaml`), and Bioconductor
`BiocCheck` / `Bioconductor/Contributions` submission steps.

## Run the tutorials

The tutorials are Jupyter notebooks. Each one names the extras it needs in its first cell;
`pip install "spaclone[full]" jupyter` covers all of them. Tutorials 02 and 05 also need the Stereo-XCR-seq LUAD chip,
one 0.98 GB file that you download from GEO yourself
([GSM9684211_D06047A2.h5ad](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9684nnn/GSM9684211/suppl/GSM9684211_D06047A2.h5ad),
sample GSM9684211 of series GSE328481) and put next to the notebook or point `SPACLONE_LUAD_H5AD` to. Tutorial 06 is
a showcase on BGI data that are not yet public.

## Pick extras

Install one or several extras in the same way, for example `pip install "spaclone[scirpy,squidpy]"`.

| Extra | Installs | Licence | Enables |
|---|---|---|---|
| `scirpy` | scirpy, awkward, mudata | BSD-3-Clause | {mod}`spaclone.ext.scirpy`; {func}`~spaclone.io.to_scirpy` / {func}`~spaclone.io.from_scirpy`; the scirpy backend of {func}`~spaclone.tl.clonotype_network` |
| `squidpy` | squidpy | BSD-3-Clause | {mod}`spaclone.ext.squidpy`; {func}`~spaclone.gex.spatially_variable_genes` |
| `spatialdata` | spatialdata, shapely | BSD-3-Clause | {func}`~spaclone.io.to_spatialdata`; fast polygon lookup in {func}`~spaclone.pp.assign_to_cells` |
| `scverse` | the three above | BSD-3-Clause | |
| `dandelion` | sc-dandelion (with scanpy < 1.13) | AGPL-3.0-or-later | {mod}`spaclone.ext.dandelion` |
| `immcantation` | Change-O (with pRESTO and airr) | AGPL-3.0 (Change-O, pRESTO); CC BY 4.0 (airr) | `MakeDb.py`, `DefineClones.py`, `CreateGermlines.py` for {mod}`spaclone.ext.immcantation`; IgBLAST and R are separate programs (below) |
| `scicsr` | CellRank (2.3 or newer on Python 3.12+, 2.0 on 3.11), deeptime, pysam | BSD-3-Clause (CellRank); LGPL-3.0 (deeptime); MIT (pysam) | CellRank's kernels in {func}`~spaclone.tl.transition_model` (`backend="cellrank"`); deeptime's transition path theory in {func}`~spaclone.tl.tpt_flux` (`backend="deeptime"`: the same numbers as the default native backend, which is 80 to 90 times faster: on the AIR-SPACE day-21 node with one CPU thread, about 20 s against 27 min); BAM input of the germline-transcript counts |
| `threadfin` | Threadfin | MIT | {mod}`spaclone.ext.threadfin` |
| `tcr` | OLGA | GPL-3.0 | {func}`~spaclone.tl.pgen`; `pgen=True` in {func}`~spaclone.tl.public_clonotypes` |
| `leiden` | leidenalg | GPL-3.0-or-later | scanpy's leidenalg backend (spaclone's own clustering uses igraph) |
| `datasets` | pooch | BSD-3-Clause | downloads in {mod}`spaclone.datasets` |
| `interactive` | nothing (the interactive figures are spaclone's own code) | MIT | {mod}`spaclone.pl.interactive`, {func}`spaclone.pl.explore`; the extra exists so that the install command stays valid |
| `images` | tifffile | BSD-3-Clause | {func}`~spaclone.io.read_tissue_mask` |
| `fast` | numba | BSD | nothing required (scanpy already installs it) |
| `full` | all of the above | all of the above | |

## Licences

spaclone's own code is MIT-licensed. It does not bundle the packages it works with: each one is a separate download,
installed by you, and you use it under its own licence. The optional packages and programs include copyleft ones
(GPL, LGPL, AGPL), as the tables show; the MIT licence of spaclone does not change their terms. The small format
fixtures of the test suite carry their own attributions (`tests/_data/formats/README.md`). The interactive figure files
embed only spaclone's own drawing code (MIT; the notice is written into each file), no third-party script.
How to cite each package: [Citing](citing.md).

| Core dependency | Licence |
|---|---|
| anndata, scanpy, h5py, numpy, pandas, scikit-learn, scipy | BSD-3-Clause |
| igraph (python-igraph) | GPL-2.0-or-later |
| matplotlib | Matplotlib licence (PSF-based) |
| pyarrow | Apache-2.0 |

| External program or data | Licence |
|---|---|
| IgBLAST | public domain (NCBI) |
| IgPhyML | GPL-2.0-or-later |
| R | GPL-2 or GPL-3 |
| alakazam, shazam, tigger, dowser, scoper | AGPL-3 |
| sciCSR (and its NMF signatures, which {mod}`spaclone.ext.scicsr` downloads when asked) | GPL-3 |
| IMGT germline sequences (`--references`) | IMGT's terms (CC BY-NC-ND 4.0); not shipped with spaclone |

The licences are those in each package's metadata at the versions tested (2026-10-31).

## Everything, with IgBLAST and R (conda)

IgBLAST, IgPhyML and the Immcantation R packages (SHazaM, TIgGER, dowser, SCOPer, alakazam) are not Python packages.
One script builds a conda environment with all of them and spaclone[full]:

```bash
git clone https://github.com/Reynold4k/spaclone.git
cd spaclone
bash scripts/install_spaclone_env.sh
conda activate spaclone          # or: micromamba activate spaclone
```

It uses micromamba, mamba or conda (and downloads micromamba when none is found), creates the environment from
`environment.yml` (Python 3.12; IgBLAST, Change-O, pRESTO and IgPhyML from bioconda; R 4.4 with the compiled
dependencies from conda-forge), installs spaclone[full] from the clone, installs alakazam, shazam, tigger, dowser and
scoper from CRAN (their conda builds are several releases behind) and ends with `check_install()`. Options:

| Option | |
|---|---|
| `--prefix DIR` / `--name NAME` | where the environment goes (default: a named environment `spaclone`) |
| `--python 3.11` | another Python version |
| `--references DIR` | also download the IMGT germlines and build the IgBLAST databases in `DIR` (Immcantation's `fetch_imgtdb.sh` and `imgt2igblast.sh`) and point spaclone at them |
| `--with-scicsr` | also build the original sciCSR as two separate environments (R 4.3 with Seurat 4 and sciCSR; Python 3.8 with CellRank 1.5, which sciCSR needs and which cannot share spaclone's Python) |
| `--no-r` | skip R |

`conda env create -f environment.yml` alone gives the same environment without the CRAN packages.

## External programs without the script

spaclone finds a program through an explicit argument, then an environment variable, then the folder of the running
Python (programs that pip put into this environment), then `PATH`:

| Program | Install | Variable |
|---|---|---|
| IgBLAST and its data | `conda install -c bioconda igblast`, or [NCBI](https://ncbi.github.io/igblast/) | `SPACLONE_IGBLAST` (program or folder), `SPACLONE_IGDATA` (or IgBLAST's own `IGDATA`) |
| IMGT germlines (IMGT-gapped FASTA) and IgBLAST databases | Immcantation's `fetch_imgtdb.sh` + `imgt2igblast.sh` | `SPACLONE_GERMLINES` (folder of `imgt_<species>_IGHV.fasta`, ...) |
| Change-O | `pip install "spaclone[immcantation]"` | `SPACLONE_CHANGEO` (folder) |
| R with alakazam, shazam, tigger, dowser, scoper | `install.packages(c("alakazam", "shazam", "tigger", "dowser", "scoper"))` | `SPACLONE_RSCRIPT` |
| IgPhyML | `conda install -c bioconda igphyml` | `SPACLONE_IGPHYML` |
| The original sciCSR | `bash scripts/install_spaclone_env.sh --with-scicsr` | `SPACLONE_SCICSR_RSCRIPT`, `SPACLONE_SCICSR_PYTHON` |

`check_install()` reports each of them, with its version and path.

## Tested installations

Fresh environments built with plain `pip` from the built wheel on Linux, each followed by `pip check` and the test
suite with the docstring examples. spaclone 1.2.0 (2026-11-16):

| Python | Install | Resolved versions | Result |
|---|---|---|---|
| 3.11 | core + `[interactive]`, lowest supported versions | numpy 2.0.2, pandas 2.2.3, scipy 1.13.1, anndata 0.10.9, matplotlib 3.8.4, pyarrow 16.1.0 | all tests and docstring examples pass; the browser tests skip (no Playwright) |
| 3.12 | `[full]` | numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, anndata 0.13.4, scanpy 1.12.6, scirpy 0.26.1, squidpy 1.8.4, SpatialData 0.9.0, sc-dandelion 1.0.2, CellRank 2.4.0, deeptime 0.5.0, Threadfin 4.7.0, Change-O 1.3.5 | every optional Python feature available; all tests, the docstring examples and the slow tests pass; the README examples run as written |
| 3.13 | `[full]` | as 3.12 | all tests and docstring examples pass |

The Bioconda package of spaclone 1.2.0 (2026-11-17, Linux): `conda create -c conda-forge -c bioconda spaclone` alone
(the solver chose Python 3.13.18 with numpy 2.5.5, pandas 3.1.1, anndata 0.13.4 and scanpy 1.13.0) and with
`python=3.11`, `python=3.12` and `python=3.13`. Each environment passed `pip check`, `spaclone --help` and a run of the
synthetic example (trust report, lineage trees, the interactive explorer); the test suite was not run there.
`pip install "spaclone[full]"` in the first environment passed `pip check` and the same run.

The tutorials were re-executed with 1.2.0 in the environment of the 1.0.3 row for Python 3.12 below (the same package
versions, Threadfin 4.6.2, one BLAS thread). The browser tests of the interactive figures (`pytest -m browser`) ran in
Chromium 159 and Firefox 159 (Playwright 1.65) on Python 3.12; WebKit is in the CI browser job. spaclone 1.1.0
(2026-11-16) passed on the same three Pythons with core + `[interactive]`. spaclone 1.0.3 (2026-11-16):

| Python | Install | Resolved versions | Result |
|---|---|---|---|
| 3.11 | core, lowest supported versions | numpy 2.0.2, pandas 2.2.3, scipy 1.13.1, anndata 0.10.9, matplotlib 3.8.4, pyarrow 16.1.0, scanpy 1.11.5 | all tests pass |
| 3.12 | `[full]` | numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, anndata 0.13.4, scanpy 1.12.6, scirpy 0.26.1, squidpy 1.8.4, SpatialData 0.9.0, sc-dandelion 1.0.2, CellRank 2.4.0, deeptime 0.5.0, Threadfin 4.6.2, Change-O 1.3.5 | every optional Python feature available; all tests and the slow tests pass; the README examples run as written; the tutorials were executed in this environment (with Jupyter, one BLAS thread) |
| 3.13 | `[full]` | as 3.12 (scanpy 1.12.6: the `dandelion` extra's pin, see below) | every optional Python feature available; all tests pass |
| 3.11 | `[full]` + Jupyter | numpy 2.4.6, pandas 2.3.3, scipy 1.16.3 (CellRank 2.0.7 needs pygam, which pins scipy < 1.17), anndata 0.12.19, scanpy 1.11.5, scirpy 0.22.5, Threadfin 4.6.2 | tutorials 04, 05, 07 and 08 give the published numbers, except the Leiden cluster sizes of tutorial 04 (scipy 1.16, see {func}`~spaclone.gex.cluster`) and the last digits of Threadfin's numbers |

spaclone's own results do not depend on the number of CPUs. Two things can still differ between installations: the
last digits of Threadfin's numbers, with the number of BLAS threads and with the numpy and scipy versions (the
tutorials ran with one thread), and Leiden clusters, with the versions of scipy, numpy and scikit-learn.

Earlier checks (2026-11-16, spaclone 1.0.2): Python 3.12 and 3.13 with the core and `[datasets]` (scanpy 1.13.0 on
3.13): all tests pass and the README examples run as written. (2026-10-31, spaclone 1.0.0): Python 3.11 `[full]`
(scirpy 0.22, CellRank 2.0.7, every optional Python feature available), and `scripts/install_spaclone_env.sh` (conda)
on Python 3.12: the `[full]` stack + IgBLAST 1.22, Change-O 1.3.5, IgPhyML, R 4.4 with alakazam 1.5.0, shazam 1.4.0,
tigger 1.2.0, dowser 2.5.2, scoper 1.6.0; all tests passed, including the IgBLAST / Change-O / SHazaM / dowser round
trips, and `--references` built the IMGT databases.

The external programs used in these tests were IgBLAST 1.22, Change-O 1.3.5 and R 4.5 with alakazam 1.5.0, shazam
1.4.0, tigger 1.2.0, dowser 2.5.2 and scoper 1.6.0; the original sciCSR 0.3.5 ran in its own environment (R 4.3,
Seurat 4.4; Python 3.8, CellRank 1.5.1).

## When something goes wrong

- **Packages missing although pip said they were installed.** A `PYTHONPATH` set in the shell makes pip treat the
  packages on that path as installed. Run `unset PYTHONPATH` before creating the environment and before using it.
- **`broken` in `check_install()`.** The package is there but its import fails; the error is shown. sc-dandelion 0.5
  needs `matplotlib<3.9`; sc-dandelion 1.0 or newer has no such pin (its clone calls differ from 0.5, see [Working
  with established packages](ecosystem.md)). The `dandelion` extra, and with it `full`, pins `scanpy<1.13` because
  sc-dandelion 1.0.1 does not import with scanpy 1.13.0 (`No module named 'scanpy.plotting._tools'`); the pin goes
  when Dandelion supports it.
- **A program found but `broken`.** It is on `PATH` but does not run, typically a script whose Python cannot see its
  packages (for example Change-O installed with `pip install --user` while `PYTHONNOUSERSITE` is set). Point the
  variable of the table above at a working installation.
