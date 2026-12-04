<h1 align="center">spaclone</h1>

<p align="center"><b>Spatial BCR and TCR analysis, from raw tables to biology, with every position checked against random placement</b></p>

<p align="center">
  <a href="https://pypi.org/project/spaclone/"><img src="https://img.shields.io/pypi/v/spaclone?style=flat-square&color=2a78d6&label=PyPI" alt="PyPI version"></a>
  <a href="https://bioconda.github.io/recipes/spaclone/README.html"><img src="https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg?style=flat" alt="install with bioconda"></a>
  <a href="https://pypi.org/project/spaclone/"><img src="https://img.shields.io/pypi/pyversions/spaclone?style=flat-square&color=2a78d6" alt="Python versions"></a>
  <a href="https://github.com/Reynold4k/spaclone/blob/main/LICENSE"><img src="https://img.shields.io/badge/licence-MIT-2a78d6?style=flat-square" alt="MIT licence"></a>
  <a href="https://github.com/Reynold4k/spaclone/actions/workflows/test.yaml"><img src="https://img.shields.io/github/actions/workflow/status/Reynold4k/spaclone/test.yaml?branch=main&style=flat-square&label=tests" alt="tests"></a>
  <a href="https://doi.org/10.5281/zenodo.23826886"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23826886-2a78d6?style=flat-square" alt="DOI 10.5281/zenodo.23826886"></a>
</p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/00_airspace_clone_map.png" width="100%" alt="spaclone.pl.clone_map on the six lymph nodes of the AIR-SPACE time course (mock, days 3, 7, 10, 14 and 21): the five largest IGH clones of each node as trees over their beads, with clones found in more than one mouse in bright colours and joined by dashed lines"></p>

<p align="center"><sub>The five largest B-cell clones (IGH) of each lymph node in the AIR-SPACE time course; every time point is a different mouse.<br>Bright colours and dashed links, added for this figure: the same or a similar clone found in another mouse. White outline: B-cell-rich area.<br><a href="https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/07_airspace_time_course.ipynb">Tutorial 07</a> draws the clone map of every day.</sub></p>

> [!IMPORTANT]
> **Short-read and long-read data start differently.** spaclone reads both, for BCR and TCR: short reads (10x / Illumina via Cell Ranger, TRUST4, MiXCR, AIRR) and long reads (R2C2 ONT such as AIR-SPACE, 1D ONT such as spAIRR-seq / SIRUP, PacBio HiFi such as Spatial VDJ).
> Short-read records go straight to the analyses. Long-read records first go through `spc.pp.preprocess_long_read(..., technology=...)`, which removes indels, chimeras, UMI collisions and germline SNPs before SHM, clones and trees ([tutorial 10](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/10_shortread_vs_longread_preprocessing.ipynb)).
> Long-read data that have not been preprocessed give one `spc.LongReadDataWarning` when read.

| Start here | |
|---|---|
| **Short-read data** (10x, Illumina) | [Quick start](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/01_quickstart.ipynb), then the [public spatial VDJ datasets](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/11_public_spatial_vdj_atlas.ipynb) |
| **Long-read data** (R2C2 ONT, 1D ONT, PacBio HiFi) | [Short-read vs long-read preprocessing](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/10_shortread_vs_longread_preprocessing.ipynb) first, then any analysis below |

<p align="center"><sub>Each figure below is the spaclone function named in its header, on an AIR-SPACE mouse lymph node (public, GEO GSE286452) and, as a showcase, the StereoIR mouse spleen (Stereo-seq, BGI; data not yet public), drawn by <a href="https://github.com/Reynold4k/spaclone/blob/main/docs/_static/homepage/make_homepage.py">make_homepage.py</a>.<br>Every other figure, with the code that draws it, is in the <a href="https://github.com/Reynold4k/spaclone/tree/main/docs/tutorials">tutorials</a>.</sub></p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/01_airspace_hotspot_overview.png" width="100%" alt="spaclone.pl.hotspot_overview on an AIR-SPACE mouse lymph node, day 21: the switched share (CSR) and the mutated share (SHM) over the node, with the CSR hotspots outlined and numbered"></p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/02_stereoir_hotspot_overview.png" width="100%" alt="spaclone.pl.hotspot_overview on the StereoIR mouse spleen: switched-share and mutated-share maps with the CSR and SHM hotspots and the numbered regions where they overlap"></p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/03_airspace_csr_map.png" width="100%" alt="spaclone.pl.csr_map on the AIR-SPACE lymph node: switched share, dominant switched class and one map per isotype in IgH locus order, arcs for the class switches within clones and the isotype mix of each region"></p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/04_stereoir_csr_map.png" width="100%" alt="spaclone.pl.csr_map on the StereoIR spleen: switched share, dominant switched class and one map per isotype in IgH locus order, arcs for the class switches within clones and the isotype mix of each region"></p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/05_airspace_csr_flow.png" width="100%" alt="spaclone.pl.csr_flow on the AIR-SPACE lymph node: sciCSR class-switch potential of every bead, with the transition flow of the chain as streamlines"></p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/06_stereoir_csr_flow.png" width="100%" alt="spaclone.pl.csr_flow on the StereoIR spleen: sciCSR class-switch potential of every bin, with the transition flow of the chain as streamlines"></p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/07_stereoir_region_zoom.png" width="100%" alt="spaclone.pl.region_zoom on the StereoIR spleen: one region where CSR and SHM hotspots overlap, with its isotypes, mutated loci and transcriptome identity"></p>

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/08_stereoir_lineage_tree.png" width="100%" alt="spaclone.pl.lineage_tree on the StereoIR spleen: a germline-rooted lineage tree with every tip joined to its position on the section"></p>

## Related tools

Spatial immune-repertoire analysis is young. The closest public work (October 2026):

- [Stereo-XCR-seq analysis code](https://github.com/fengyu9481/Stereo-XCR-seq-LUAD) (Zhan et al., *Nat Commun* 2026, [doi](https://doi.org/10.1038/s41467-026-75405-x)): Stereo-seq BCR maps, a Gi* SHM hotspot map and per-cell class switching.
- [AIR-SPACE](https://github.com/ShaowenJCornell/AIR-SPACE) (Jiang et al., *PNAS* 2026, [doi](https://doi.org/10.1073/pnas.2504742123)): bead-level BCR maps, regional SHM and IgPhyML trees with tips on beads.
- [SIRUP](https://github.com/hoehnlab/SIRUP) (Melton et al., bioRxiv 2026, [doi](https://doi.org/10.64898/2026.11.28.768937)): long-read ONT spatial BCR/TCR two-stage UMI + spot consensus, gap/chimera QC, neighbor bleedover collapsing and Dowser trees.
- [LongAIRR](https://github.com/imkellerlab/LongAIRR) (Schuck et al., bioRxiv 2026, [doi](https://doi.org/10.64898/2026.06.22.733709)): long-read ONT/PacBio AIRR-seq consensus and annotation pipeline.
- [Spatial VDJ](https://doi.org/10.5281/zenodo.7326539) (Engblom et al., *Science* 2023): Visium BCR/TCR, isotype regions, putative class-switch events and trees split by follicle.
- [BAITS](https://github.com/zenglab-pku/BAITS) (2026): a Python package for per-location QC, clone families and B-cell aggregates.
- [McEnany, Good & Cvijović](https://github.com/icvijovic/tonsil-spatial) (bioRxiv 2025, [doi](https://doi.org/10.1101/2025.10.31.685876)): lineage trees with follicle-labelled tips and a migration model.
- [Platypus](https://cran.r-project.org/package=Platypus) had a Visium spatial module in 2022 (isotype and SHM on the image, lineage arrows); it was removed in version 3.6.0.
- Single-cell building blocks: [sciCSR](https://github.com/Fraternalilab/sciCSR) and [Dowser](https://doi.org/10.1371/journal.pcbi.1009885) (class-switch models and tests on trees), [scirpy](https://github.com/scverse/scirpy), [Dandelion](https://github.com/tuonglab/dandelion) and [Immcantation](https://immcantation.readthedocs.io).

spaclone adds the following, and the public record shows none of it elsewhere:

- location-trust tests against depth-matched random placement;
- CSR and SHM hotspots with family-wise thresholds and clone-level nulls, and tested overlap regions with their transcriptome identity;
- class-switch potential, transitions and fluxes on spatial graphs;
- Threadfin clone states on tissue;
- one package across sequencing technologies.

## Get started

```bash
pip install spaclone              # core: reading, QC, trust tests, BCR and TCR analysis, plots
pip install "spaclone[datasets]"  # + the downloader of the public example data used below
pip install "spaclone[full]"      # + every package in "Integrates" below (the downloader included)
```

Or with conda, from [Bioconda](https://bioconda.github.io/recipes/spaclone/README.html):

```bash
conda install -c conda-forge -c bioconda spaclone   # the core; the extras come from pip in the same environment
```

```python
import spaclone as spc

# a public AIR-SPACE lymph node, day 21 (GEO GSE286452): 78 MB, downloaded once and checked by sha256
data = spc.read(*spc.datasets.airspace("D21"))   # your own section: spc.read("section.h5ad", "airr.tsv")
report = spc.run(data)
print(report.verdict)
```

Cell-type columns and own types are detected when unambiguous (`cell_type_key="auto"`, `own_types="auto"`) and
otherwise named in the report. From the shell, `spaclone run` writes the same report
([command line](https://github.com/Reynold4k/spaclone/blob/main/docs/cli.md)).

`spc.read` recognises both files from their contents: the transcriptome (h5ad from scanpy, squidpy or Stereopy, Space
Ranger Visium SD / HD, Stereo-seq GEF / GEM, Xenium, Slide-seq, SpatialData) and the receptor table (AIRR from Cell
Ranger, TRUST4, IgBLAST / Change-O, MiXCR, scirpy or Dandelion; 10x contigs; MiXCR 3 / 4; TRUST4 reports; Change-O;
Dandelion; scirpy). Other tables (immunoSEQ, BD, Parse, VDJtools, immunarch …) read with a column mapping;
`spc.io.sniff(path)` shows what was detected. `spc.run` filters the records and runs every location-trust test the
data allow:

| You get back | |
|---|---|
| `report.verdict` | Can clone positions be trusted? With `report.verdict_molecule` and `report.verdict_clone`, one per level |
| `report.tests()` | One row per test and locus: observed, chance, ratio, p, BH q, verdict |
| `report.plot()` | The one-page trust report |
| `report.methods()` | A methods paragraph with every parameter and reference |

Then the biology. Class switching and hypermutation, on the same AIR-SPACE node:

```python
hot = spc.bcr.hotspot_workflow(data)                # CSR and SHM hotspots, their regions, GEX identity
spc.pl.hotspot_atlas(hot)                           # the flagship figure
spc.pl.csr_map(hot)                                 # isotypes and class switches along the IgH locus
```

Lineage trees from assembled contigs use `bcr.lineage_workflow` (requiring `sequence`, `v_sequence_alignment`,
`v_germline_alignment` and `v_germline_start`, as IgBLAST `-outfmt 19` and TRUST4 write them). For long-read MiXCR
spatial tables (such as AIR-SPACE R2C2), preprocess with `pp.preprocess_long_read` and build germline-rooted parsimony
trees directly from V alignments with `bcr.build_longread_trees`:

```python
# long-read spatial BCR/TCR preprocessing (R2C2/AIR-SPACE, ONT/SIRUP, PacBio HiFi)
raw = spc.io.read_airspace(*spc.datasets.airspace("D21"), collapse=None, long_read_qc=True)
lr = spc.pp.preprocess_long_read(raw, technology="r2c2")
air = spc.bcr.isotype(lr.air[lr.air["lr_pass_lineage"]], species="mouse")
trees_lr = spc.bcr.build_longread_trees(air, traits=("isotype",))
```

A synthetic section also provides assembled contigs with lineages planted to check `bcr.lineage_workflow` against:

```python
# synthetic section (simulated, no download): contigs with V alignments and planted B-cell lineages
syn = spc.datasets.synthetic_example(sequences=True)
trees = spc.bcr.lineage_workflow(syn)               # lineage trees with every tip on the section
spc.pl.lineage_gallery(trees, "lineages")           # one figure per tree and an index table
spc.sim.score_lineages(trees, syn)                  # each tree against the planted one
```

## What it does

| | | |
|---|---|---|
| **Read anything**<br>Spatial transcriptome and receptor files, detected automatically | **Trust first**<br>Molecule- and clone-level tests against random placement that keeps local Ig RNA depth | **Class switching and hypermutation**<br>Switched- and mutated-share maps with family-wise hotspots |
| **Hotspot atlas**<br>Where CSR and SHM hotspots overlap, and the transcriptome identity of each region | **CSR dynamics**<br>sciCSR's CSR potential, transition models and fluxes, on tissue | **Lineages**<br>Germline-rooted trees with every tip on the section |
| **Repertoire in space**<br>Expansion, diversity, overlap, networks and public clonotypes by region | **Where clones gather**<br>Calibrated clonal scans, niche profiles and clone states | **Your own test**<br>Any statistic against random placement with `nulls.placebo` |

Every statistic reproduces the numbers of the analyses it came from (AIR-SPACE and Stereo-XCR-seq LUAD, public; StereoIR, BGI data not yet public): of 4,001 recorded values, 3,302 are equal, 310 agree within Monte-Carlo tolerance, 17 have no archived value, 7 differ for documented reasons and 365 are new or informational ([validation](https://github.com/Reynold4k/spaclone/blob/main/docs/validation.md)).

## Integrates

| Package | What spaclone does with it, spatially | Install |
|---|---|---|
| [scanpy](https://scanpy.readthedocs.io) · [anndata](https://anndata.scverse.org) | Transcriptome workflow on spots: QC, clusters, regions (germinal centres, areas of antibody-secreting cells (ASC: plasmablasts and plasma cells), T zones), DE with regions as replicates; one container for spots and receptor records | core |
| [squidpy](https://squidpy.readthedocs.io) | Neighbourhood enrichment, co-occurrence and spatial autocorrelation of receptor-derived labels (`ext.squidpy`) | `[squidpy]` |
| [scirpy](https://scirpy.scverse.org) | Clonotypes, expansion, diversity, overlap and V(D)J usage per spatial unit, mapped back to tissue (`ext.scirpy`) | `[scirpy]` |
| [SpatialData](https://spatialdata.scverse.org) | SpatialData in and out: records as points, spots as shapes (`io.to_spatialdata`) | `[spatialdata]` |
| [Dandelion](https://sc-dandelion.readthedocs.io) | Clone calls written back to records and loci, and compared with spaclone's (`ext.dandelion`) | `[dandelion]` |
| [Immcantation](https://immcantation.readthedocs.io): IgBLAST · Change-O · SHazaM · dowser · IgPhyML | Germlines, mutation counts and lineage trees that keep their tissue positions (`ext.immcantation`) | `[immcantation]` + IgBLAST, R |
| [sciCSR](https://github.com/Fraternalilab/sciCSR) | CSR potential, SHM score, transition models and transition-path fluxes on tissue (`bcr.csr_potential`, `tl.tpt_flux`, `pl.csr_flow`), and a bridge to the R package (`ext.scicsr`; 103 of 103 parity checks match sciCSR 0.3.5) | `[scicsr]` |
| [CellRank](https://cellrank.readthedocs.io) · [deeptime](https://deeptime-ml.github.io) | CellRank's transition kernels on spatial neighbour graphs (`tl.transition_model`), deeptime's transition path theory (`tl.tpt_flux`) | `[scicsr]` |
| [Threadfin](https://github.com/Reynold4k/Threadfin) | Clone-state landscapes on spots and loci, with calibrated spatial readouts (`ext.threadfin`) | `[threadfin]` |
| [OLGA](https://github.com/statbiophys/OLGA) | Generation probabilities of public TCR clonotypes (`tl.public`) | `[tcr]` |

`spc.check_install()` shows which of these work on your machine and the command that enables each missing one.

## Tutorials

| | |
|---|---|
| [Quick start](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/01_quickstart.ipynb) | One call on data with and without real positions |
| [Is my data spatial?](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/02_is_my_data_spatial.ipynb) | AIR-SPACE against Stereo-XCR-seq LUAD; a published QC metric under placebo. Needs the LUAD chip, downloaded by hand (below) |
| [Short-read vs long-read preprocessing](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/10_shortread_vs_longread_preprocessing.ipynb) | Side-by-side guide distinguishing short-read vs long-read BCR/TCR preprocessing (`r2c2`, `ont`, `pacbio_hifi` vs Illumina/10x), tested on AIR-SPACE, SIRUP MG Thymus, and Spatial VDJ Human Tonsil, with a 4-method comparison (`spaclone v1.2.0`, `v1.3.0`, `SIRUP`, `longread_umi`) |
| [Public spatial VDJ dataset gallery](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/11_public_spatial_vdj_atlas.ipynb) | Worked cookbook running spaclone across all six open-access public spatial BCR/TCR datasets (AIR-SPACE, Spatial VDJ Tonsil & Breast Cancer, SIRUP MG Thymus, SPTCR-seq GBM, Stereo-XCR-seq LUAD, Xenium Kidney TRV) plus Slide-TCR-seq access notes |
| [Class switching and mutation](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/03_bcr_class_switching_and_mutation.ipynb) | CSR maps and hotspots, SHM, lineages in germinal centres |
| [Transcriptome and repertoire](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/04_transcriptome_and_repertoire.ipynb) | GEX workflow, regions, DE, diversity, networks, niches |
| [Your own placebo](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/05_custom_placebo.ipynb) | Test any statistic against random placement. Needs the LUAD chip, downloaded by hand (below) |
| [Hotspots and lineages](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/06_hotspots_and_lineages.ipynb) | Showcase: the flagship on a Stereo-seq spleen (trust report, CSR/SHM hotspot atlas, lineage trees, sciCSR flow, Threadfin states). BGI data, not yet public: the notebook cannot be re-run until they are released; tutorial 08 runs the same functions on data anyone can get |
| [AIR-SPACE time course](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/07_airspace_time_course.ipynb) | Every analysis on all six public AIR-SPACE lymph nodes, Mock to day 21, with the package defaults and one table of the key numbers |
| [Lineages, zooms and clone states](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/08_lineages_and_clone_states.ipynb) | Lineage trees on a synthetic section with planted lineages, checked against the truth; a region zoom, the sciCSR stationary distribution and Threadfin clone-axis profiles and spanning clones on a public AIR-SPACE node |
| [Interactive figures](https://github.com/Reynold4k/spaclone/blob/main/docs/tutorials/09_interactive_figures.ipynb) | The explorer on all six AIR-SPACE lymph nodes in one HTML file (sample switcher, gene picker, clone search, region counts), and the interactive form of the other figures |

Running them needs Jupyter and the extras each notebook names in its first cell (`pip install "spaclone[full]" jupyter` covers all).
Tutorials 02 and 05 also need one file that is not downloaded for you: the Stereo-XCR-seq LUAD chip `GSM9684211_D06047A2.h5ad`
(0.98 GB; GEO sample GSM9684211, series GSE328481, [download](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9684nnn/GSM9684211/suppl/GSM9684211_D06047A2.h5ad)):
put it next to the notebook or set the environment variable `SPACLONE_LUAD_H5AD` to its path.
Reading data, the command line, concepts and the full API: [docs](https://github.com/Reynold4k/spaclone/tree/main/docs).

## Interactive figures

The spatial figures and the main other ones also come as one HTML file with their data inside: it opens offline in a
browser, can be e-mailed, and is what a notebook shows inline. Zoom into a region, switch sample or layer, pick a gene,
search clones, and count what a box or a free shape holds.

```python
spaclone.pl.explore(sections, hotspots=hot).save("explorer.html")   # sections = {"Mock": sa_mock, ..., "D21": sa_d21}
spaclone.pl.interactive.hotspot_atlas(hot)                           # the interactive form of pl.hotspot_atlas
```

<p align="center"><img src="https://raw.githubusercontent.com/Reynold4k/spaclone/main/docs/_static/homepage/09_airspace_explorer.png" width="100%" alt="spaclone.pl.explore on the six AIR-SPACE lymph nodes: the day-21 node coloured by isotype class with its CSR hotspots, the sample and layer switchers, the gene picker and the counts of a box selection"></p>

No kernel, server, WebGL or extra package is involved; where a notebook viewer does not run scripts (an untrusted
notebook, a PDF export), it shows the figure's picture. Where they work, their limits and which functions have an
interactive form: [docs/interactive.md](https://github.com/Reynold4k/spaclone/blob/main/docs/interactive.md).

## How to cite

Please cite spaclone as in [CITATION.cff](https://github.com/Reynold4k/spaclone/blob/main/CITATION.cff) (GitHub: "Cite this repository") and also cite the packages you use through it; [docs/citing.md](https://github.com/Reynold4k/spaclone/blob/main/docs/citing.md) lists which function uses which package.
spaclone is MIT-licensed; optional packages and programs keep their own licences ([install](https://github.com/Reynold4k/spaclone/blob/main/docs/install.md#licences)).

## Credits

Chen Zhu (@Reynold4k) and Claude Opus 5.5 (Anthropic)

## Licence

MIT, see [LICENSE](https://github.com/Reynold4k/spaclone/blob/main/LICENSE).
