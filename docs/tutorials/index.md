# Tutorials

Executed Jupyter notebooks with live outputs, ordered so you can jump straight to your biological question or sequencing
platform.

```{important}
**Short-read and long-read data start differently.** spaclone reads both, for BCR and TCR: short reads (10x /
Illumina via Cell Ranger, TRUST4, MiXCR, AIRR) and long reads (R2C2 ONT such as AIR-SPACE, 1D ONT such as spAIRR-seq /
SIRUP, PacBio HiFi such as Spatial VDJ). Short-read records go straight to the analyses. Long-read records first go
through `spaclone.pp.preprocess_long_read(..., technology=...)`, which removes indels, chimeras, UMI collisions and
germline SNPs before SHM, clones and trees ({doc}`10_shortread_vs_longread_preprocessing`). Reading long-read data that have not been preprocessed
gives one {class}`~spaclone.LongReadDataWarning`.
```

## Start here — pick your path

| What you want to do | Best notebook | Data required | Time |
|---|---|---|---|
| **New to spaclone?** Run one call and read a location-trust verdict | {doc}`01_quickstart` | None (synthetic, built-in) | < 1 min |
| **Long-read vs short-read BCR/TCR preprocessing** (R2C2 ONT, 1D ONT, PacBio HiFi vs Illumina/10x) | {doc}`10_shortread_vs_longread_preprocessing` | AIR-SPACE (auto-fetched) + SIRUP / Spatial VDJ | ~2 min |
| **Test if your spatial receptor positions are real** (location-trust & placebo tests) | {doc}`02_is_my_data_spatial` | AIR-SPACE + Stereo-XCR-seq LUAD | ~3 min |
| **Run spaclone on your spatial platform** (Visium, Curio Seeker, Stereo-seq, Xenium, Slide-seqV2 — all open public datasets) | {doc}`11_public_spatial_vdj_atlas` | 6 open public datasets (exact URLs inside) | ~3 min |
| **BCR biology in tissue** (class switching, SHM hotspots, lineage trees) | {doc}`03_bcr_class_switching_and_mutation` & {doc}`08_lineages_and_clone_states` | AIR-SPACE D21 (auto-fetched) / synthetic | ~3 min |
| **Full GEX + spatial repertoire toolkit** (clustering, GCs, diversity, dispersion, public clones, TCR niches) | {doc}`04_transcriptome_and_repertoire` | AIR-SPACE (auto-fetched) | ~5 min |
| **Write your own custom placebo test** | {doc}`05_custom_placebo` | AIR-SPACE + LUAD | ~2 min |
| **Explore interactive HTML tissue maps** (offline sample switcher, gene picker, clone search) | {doc}`09_interactive_figures` | AIR-SPACE (auto-fetched) | ~2 min |

## Where the tutorial data come from

- **Synthetic examples** (no download): `spaclone.datasets.synthetic_example()` and `synthetic_example(sequences=True)`
  (notebooks `01` and `08`).
- **AIR-SPACE mouse lymph nodes** (Jiang et al., *PNAS* 2026; GEO `GSE286452`; Curio Seeker + R2C2 ONT): all six time
  points (Mock and days 3–21) are built into {mod}`spaclone.datasets`, downloaded once and verified by sha256
  (`pip install "spaclone[datasets]"`; notebooks `02`, `03`, `04`, `05`, `07`, `08`, `09`, `10`, `11`).
- **Public multi-platform spatial BCR/TCR datasets** (notebooks `02`, `05`, `10`, `11`):
  - **Spatial VDJ** Human Tonsil & Breast Cancer (Engblom et al., *Science* 2023; Zenodo `10.5281/zenodo.7961605`; 10x Visium + PacBio HiFi LR & Illumina SR),
  - **SIRUP / spAIRR-seq** Human MG Thymus (Melton & Hoehn, *bioRxiv* 2026; `hoehnlab/SIRUP`; 10x Visium + 1D ONT AIRR),
  - **SPTCR-seq** Human Glioblastoma (Benotmane / Ravi et al., *Nat Commun* 2023; GEO `GSE238071` + Dryad `10.5061/dryad.h70rxwdmj`; 10x Visium + ONT TCR),
  - **Stereo-XCR-seq** Human LUAD (Zhan et al., *Nat Commun* 2026; GEO `GSE328481`; Stereo-seq CellBin short-read calls; compact `GSM9684210_D06050A2.h5ad` 109 MB or full `GSM9684211_D06047A2.h5ad` 0.98 GB),
  - **Xenium Spatial TCR** Human Kidney (GEO `GSE306852`; 10x Xenium in situ with 128 `TRAV`/`TRBV`/`TRGV`/`TRDV` probes),
  - **Slide-TCR-seq** (Liu et al., *Nat Biotech* 2022; open Slide-seqV2 GEX on CZ CELLxGENE; paired TCR login-gated on Broad `SCP1348`).
- **StereoIR mouse spleen** (notebook `06`): showcase on Stereo-seq 5′ immune-repertoire data from BGI (not yet public;
  cannot be re-run until BGI releases them; notebook `08` runs every function that only notebook `06` used on public /
  synthetic data).

Running a notebook needs Jupyter and the extras named in its first cell; `pip install "spaclone[full]" jupyter` covers
every notebook.

## All notebooks

| Notebook | What it shows |
|---|---|
| {doc}`01_quickstart` | One `spaclone.run` call on two synthetic sections (30% and 0% of molecules in their own cell): the two verdicts, the test table, the report figure, the methods text and the receptor QC figures. Runs in under a minute. |
| {doc}`02_is_my_data_spatial` | The core use case on real data, AIR-SPACE vs Stereo-XCR-seq LUAD: reading, receptor QC and filtering, records against the distance to the tissue edge, cell types, the trust report, and published-style quality metrics re-run under placebos. |
| {doc}`10_shortread_vs_longread_preprocessing` | **Essential preprocessing guide.** Side-by-side short-read vs long-read decision matrix and executed comparisons on AIR-SPACE R2C2 ONT (negative controls TRB / Mock IgD / Mock IgM before vs after `pp.preprocess_long_read` + `bcr.build_longread_trees`), SIRUP raw 1D ONT (`technology="ont"`), and Spatial VDJ PacBio HiFi vs Illumina SR on the same tonsil section, plus a 4-method landscape table (`spaclone v1.2.0`, `v1.3.0`, `SIRUP`, `longread_umi`). |
| {doc}`11_public_spatial_vdj_atlas` | **Multi-platform real-data cookbook.** Executed end-to-end gallery covering all six open-access published spatial BCR/TCR datasets (AIR-SPACE, Spatial VDJ Tonsil & Breast Cancer, SIRUP MG Thymus, SPTCR-seq GBM, Stereo-XCR-seq LUAD, Xenium Kidney TRV) plus Slide-TCR-seq access notes, with exact download links, one-line readers, spatial plots and a cross-platform summary table. |
| {doc}`03_bcr_class_switching_and_mutation` | BCR biology in tissue: isotypes and inferred cells, the isotype mix by region, switched-share maps with clone-level hotspots, isotype transitions within clones, somatic mutation from MiXCR alignments, germinal-centre region tests and lineage trees with tissue positions. |
| {doc}`04_transcriptome_and_repertoire` | The GEX workflow (QC, filtering, clustering, cell types, germinal centres, pseudobulk DE with GCs as replicates, neighbourhood enrichment) and the spatial repertoire toolkit (expansion, rarefied diversity and overlap, gene usage, CDR3 lengths, clonotype networks, clone dispersion, calibrated clonal scan, clone maps, scirpy clonotypes, public clonotypes, niche profiles and T-cell hotspots). |
| {doc}`05_custom_placebo` | Writing your own statistic and testing it with `nulls.Permute`, `nulls.Relocate`, `nulls.placebo` and `nulls.compare_designs`; why the null must preserve confounders (Ig RNA depth strata, whole units with read counts). |
| {doc}`06_hotspots_and_lineages` | Showcase on BGI Stereo-seq mouse spleen data (not yet public): the flagship workflow from two files, CSR/SHM hotspots, lineage trees, sciCSR transitions and Threadfin clone states. |
| {doc}`07_airspace_time_course` | Every AIR-SPACE analysis across all six public lymph nodes (Mock and days 3, 7, 10, 14 and 21) with package defaults and one consolidated time-course summary table. |
| {doc}`08_lineages_and_clone_states` | Reproducible counterpart to notebook 06 on open data: lineage trees on a synthetic section checked against planted truth (`sim.score_lineages`), plus region zooms, sciCSR stationary distributions and Threadfin clone states on public AIR-SPACE D21. |
| {doc}`09_interactive_figures` | Interactive offline HTML figures (`pl.explore`): all six AIR-SPACE lymph nodes in one file with sample switcher, layers, gene picker, clone search and Python selection summaries. |

```{toctree}
:maxdepth: 1
:hidden:

01_quickstart
02_is_my_data_spatial
10_shortread_vs_longread_preprocessing
11_public_spatial_vdj_atlas
03_bcr_class_switching_and_mutation
04_transcriptome_and_repertoire
05_custom_placebo
06_hotspots_and_lineages
07_airspace_time_course
08_lineages_and_clone_states
09_interactive_figures
```
