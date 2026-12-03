# Release & Distribution Guide (PyPI, Bioconda, Bioconductor)

`spaclone` is a pure-Python package already distributed on **PyPI** and **Bioconda**, and now ships a ready-to-submit
Bioconductor R/`basilisk` wrapper package (`spacloneR`) under `packaging/bioconductor/spacloneR/`.

---

## 1. PyPI (`spaclone 1.3.0`)

`.github/workflows/release.yaml` is already configured for PyPI Trusted Publishing (OIDC):

1. Verify `main` CI (`test.yaml` and `docs.yaml`) is 100% green.
2. Create and publish a GitHub Release tagged **`v1.3.0`** on `https://github.com/Reynold4k/spaclone/releases/new`
   (or via `gh release create v1.3.0 --title "spaclone 1.3.0" --notes-file ...`).
3. GitHub Actions automatically builds the wheel and sdist (`python -m build`), validates metadata (`twine check`), and
   publishes `spaclone==1.3.0` to PyPI.

To test the exact build locally before tagging:

```bash
python -m build
python -m twine check dist/*
```

---

## 2. Bioconda (`recipes/spaclone/meta.yaml`)

`spaclone` is already listed on Bioconda (`bioconda/bioconda-recipes/recipes/spaclone/meta.yaml`, v1.2.0). After PyPI
publishes `spaclone-1.3.0.tar.gz`:

1. Fetch the exact SHA-256 of the published PyPI sdist:
   ```bash
   curl -sL https://pypi.org/packages/source/s/spaclone/spaclone-1.3.0.tar.gz | sha256sum
   ```
2. Replace `sha256:` in `packaging/bioconda/meta.yaml` with that hash.
3. Fork/clone `https://github.com/bioconda/bioconda-recipes`, copy `packaging/bioconda/meta.yaml` to
   `recipes/spaclone/meta.yaml`, and open a pull request to `bioconda/bioconda-recipes` (Bioconda CI builds and tests
   automatically).

---

## 3. Bioconductor (`spacloneR` via `basilisk`)

### Why a `basilisk` R wrapper is required

**Bioconductor strictly accepts R packages** (containing `DESCRIPTION`, `NAMESPACE`, R source, `.Rd` man pages, and a
compiled R vignette) checked by `R CMD check` and `BiocCheck`. Pure Python packages cannot be submitted directly to
`Bioconductor/Contributions`. The official Bioconductor mechanism for wrapping Python bioinformatics packages (used by
`zellkonverter`, `velociraptor`, `scviR`, etc.) is an R package powered by **`basilisk`**, which manages a pinned
isolated Python environment and bridges Bioconductor's `SpatialExperiment` / `SingleCellExperiment` objects cleanly.

### Pre-submission checks in R / Bioconductor (`devel`)

> **Important:** Make sure `spaclone==1.3.0` is live on PyPI first (Step 1 above), because `R/basilisk.R` pins
> `pip = c("spaclone==1.3.0")` as required by `BiocCheck`.

1. Copy `packaging/bioconductor/spacloneR/` into a standalone GitHub repository (Bioconductor requires one package per
   repository, e.g. `https://github.com/Reynold4k/spacloneR`), making sure `configure` has executable permissions
   (`chmod +x configure`).
2. Validate inside the official Bioconductor `devel` container (Linux, R >= 4.4):
   ```bash
   docker run --rm -v "$(pwd):/pkg" -w /pkg bioconductor/bioconductor_docker:devel bash -lc '
     Rscript -e "BiocManager::install(c(\"basilisk\", \"SpatialExperiment\", \"BiocStyle\", \"BiocCheck\", \"testthat\"), update = FALSE, ask = FALSE)"
     R CMD build spacloneR
     R CMD check --no-manual spacloneR_0.99.0.tar.gz
     Rscript -e "BiocCheck::BiocCheck(\"spacloneR_0.99.0.tar.gz\")"
   '
   ```
3. Fix any `BiocCheck` notes/warnings (confirm 0 errors and 0 warnings).
4. Submit to Bioconductor by opening a new package submission issue at:
   `https://github.com/Bioconductor/Contributions/issues/new`
   referencing `https://github.com/Reynold4k/spacloneR` (starting at `Version: 0.99.0`).
