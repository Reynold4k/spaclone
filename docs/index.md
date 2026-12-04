# spaclone

```{image} _static/overview_light.png
:class: only-light
:width: 100%
:alt: spaclone overview: reading spatial transcriptome and receptor files, QC, the trust report, CSR and SHM hotspot maps, the hotspot atlas with each region's transcriptome identity, CSR potential and flow, lineage trees on tissue, clone states, clone maps, isotypes by region, a placebo test, and the integrated packages.
```

```{image} _static/overview_dark.png
:class: only-dark
:width: 100%
:alt: spaclone overview: reading spatial transcriptome and receptor files, QC, the trust report, CSR and SHM hotspot maps, the hotspot atlas with each region's transcriptome identity, CSR potential and flow, lineage trees on tissue, clone states, clone maps, isotypes by region, a placebo test, and the integrated packages.
```

```{important}
**Short-read and long-read data start differently.** spaclone reads both, for BCR and TCR: short reads (10x /
Illumina via Cell Ranger, TRUST4, MiXCR, AIRR) and long reads (R2C2 ONT such as AIR-SPACE, 1D ONT such as spAIRR-seq /
SIRUP, PacBio HiFi such as Spatial VDJ). Short-read records go straight to the analyses. Long-read records first go
through `spaclone.pp.preprocess_long_read(..., technology=...)`, which removes indels, chimeras, UMI collisions and
germline SNPs before SHM, clones and trees ({doc}`tutorials/10_shortread_vs_longread_preprocessing`). Reading long-read data that have not been preprocessed
gives one {class}`~spaclone.LongReadDataWarning`.
```

Is spatial immune-receptor data spatial? spaclone tests whether BCR and TCR molecules or calls sit where their cells
were, and maps where clonal features concentrate, with every statistic compared against an explicit null design.

Around these tests it covers the whole analysis: readers for the mainstream spatial and receptor formats, receptor QC
and filtering, the transcriptome, B-cell receptor biology (class-switch and mutation hotspots with the regions where
they overlap, lineage trees on the tissue, sciCSR transitions, Threadfin clone states) and repertoire statistics.
{doc}`tutorials/10_shortread_vs_longread_preprocessing` shows how to choose between short-read and long-read BCR/TCR
preprocessing (`r2c2`, `ont`, `pacbio_hifi` vs Illumina/10x), {doc}`tutorials/11_public_spatial_vdj_atlas` walks
through all six open-access public spatial BCR/TCR datasets (Visium, Curio Seeker, Stereo-seq and Xenium),
{doc}`tutorials/07_airspace_time_course` runs every analysis on six public lymph nodes, and
{doc}`tutorials/08_lineages_and_clone_states` builds lineage trees on a synthetic section and checks them against the
lineages planted in it. {doc}`tutorials/06_hotspots_and_lineages` is a showcase of the whole workflow on a mouse spleen
whose data (BGI) are not yet public: it cannot be re-run until they are released.

```{toctree}
:maxdepth: 2

why
install
reading_data
cli
concepts
tutorials/index
interactive
ecosystem
api
validation
citing
changelog
```
