"""Reader for Spatial VDJ clonotype + count-matrix exports (Engblom et al., *Science* 2023).

Spatial VDJ distributes each tissue section as a pair of files:

* a MiXCR (or AIRR) **clonotype table** (one row per clone: ``cloneId``, V/D/J/C calls, ``aaSeqCDR3`` / ``nSeqCDR3``,
  optional ``allVAlignments``), and
* a **clone × spot** or **spot × clone** UMI/read count matrix:
  - LR-SpatialVDJ (PacBio HiFi): rows = ``st_barcode`` (16-bp Visium barcodes), columns = integer ``cloneId``
    (``*-umi-count.tsv``);
  - SR-SpatialVDJ (Illumina semi-nested): rows = ``clonotype<id>``, columns = Visium barcodes
    (``*_count_matrix.csv``).

:func:`read_spatial_vdj` detects the matrix orientation automatically from the barcode pattern, extracts non-zero
``(spot, clone)`` records in vectorised NumPy, joins the clonotype annotations, and pairs the table with a spatial GEX
source (Space Ranger folder or AnnData) via :func:`spaclone.io.read`.

References
----------
Engblom et al. 2023, doi:10.1126/science.adf8486 (Spatial VDJ; Zenodo 10.5281/zenodo.7961605).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd

from spaclone import _longread_hint as LR
from spaclone.io._container import SpatialAIR
from spaclone.io._table import peek_table
from spaclone.io.receptors import read_receptors

__all__ = ["read_spatial_vdj"]

logger = logging.getLogger("spaclone")

_DNA_BC = re.compile(r"^[ACGTacgt]{12,}(?:-\d+)?$")
_CLONOTYPE_PREFIX = re.compile(r"^(?:clonotype|clone)[_\-:\s]*", re.IGNORECASE)


def _norm_clone_id(values: Sequence[Any]) -> np.ndarray:
    """Normalise clone ids across MiXCR integer ids (``0``, ``'0'``) and matrix labels (``'clonotype0'``)."""
    out = []
    for v in values:
        if pd.isna(v):
            out.append("")
            continue
        s = str(v).strip()
        s = _CLONOTYPE_PREFIX.sub("", s)
        if s.endswith(".0") and s[:-2].isdigit():
            s = s[:-2]
        out.append(s)
    return np.asarray(out, dtype=object)


def _barcode_share(labels: Sequence[Any]) -> float:
    sample = [str(x).strip() for x in list(labels)[:500] if not pd.isna(x)]
    if not sample:
        return 0.0
    return float(sum(bool(_DNA_BC.match(s)) for s in sample) / len(sample))


def _load_matrix(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        out = source.copy()
        if not isinstance(out.index, pd.RangeIndex):
            name = str(out.index.name) if out.index.name is not None else "_index"
            if name in out.columns:
                name = "_index"
            out.insert(0, name, out.index.to_numpy(dtype=object))
            out = out.reset_index(drop=True)
        return out
    p = Path(source)
    head = peek_table(p, n=5)
    return pd.read_csv(p, sep=head.sep, low_memory=False)


@LR.reader("read_spatial_vdj")
def read_spatial_vdj(
    gex: ad.AnnData | str | Path | None,
    clonotypes: str | Path | pd.DataFrame,
    count_matrix: str | Path | pd.DataFrame,
    *,
    count_type: Literal["umis", "reads"] = "umis",
    loci: Sequence[str] | None = None,
    min_count: float = 1.0,
    orientation: Literal["auto", "spots_by_clones", "clones_by_spots"] = "auto",
    library_id: str | None = None,
    technology: str = "Spatial VDJ",
    **read_kwargs: Any,
) -> SpatialAIR | pd.DataFrame:
    """Read a Spatial VDJ clonotype table + spot count matrix, optionally paired with spatial GEX.

    Parameters
    ----------
    gex
        Spatial GEX source (Space Ranger ``outs/`` folder, ``.h5ad``, or ``AnnData``). Pass ``None`` to return only
        the per-(spot, clone) receptor ``DataFrame`` without spatial coordinates.
    clonotypes
        MiXCR ``exportClones`` (or AIRR) clonotype table (path or ``DataFrame``) carrying ``cloneId`` (or ``clone_id``),
        V/D/J/C calls and CDR3/junction sequences.
    count_matrix
        Wide UMI or read count matrix (path or ``DataFrame``): either rows = spatial barcodes and columns = clone IDs
        (LR-SpatialVDJ ``*-umi-count.tsv``), or rows = clone IDs (e.g. ``clonotype0``) and columns = spatial barcodes
        (SR-SpatialVDJ ``*_count_matrix.csv``).
    count_type
        Meaning of the non-zero entries of ``count_matrix``: ``"umis"`` (sets ``umi_count``, default for LR-SpatialVDJ
        UMI matrices) or ``"reads"`` (sets ``consensus_count``).
    loci
        Keep only these loci (e.g. ``("IGH", "IGK", "IGL")`` or ``("TRA", "TRB")``). ``None`` keeps all loci.
    min_count
        Keep ``(spot, clone)`` entries with count ``>= min_count`` (default ``1``).
    orientation
        Matrix orientation: ``"auto"`` (detect from DNA-barcode patterns and ``st_barcode`` header),
        ``"spots_by_clones"`` or ``"clones_by_spots"``.
    library_id
        Library label passed through to :func:`spaclone.io.read`.
    technology
        Free-text label stored in ``meta["technology"]``.
    **read_kwargs
        Further keyword arguments forwarded to :func:`spaclone.io.read` when ``gex`` is provided (e.g. ``unit_um=``,
        ``min_overlap=``, ``columns=``). Defaults to ``columns="all"`` so extra MiXCR columns such as
        ``allVAlignments`` are preserved.

    Returns
    -------
    SpatialAIR or pandas.DataFrame
        A :class:`~spaclone.io.SpatialAIR` when ``gex`` is given (with ``meta["level"] = "clone_spot"``), else the
        per-(spot, clone) AIRR-named ``DataFrame`` with ``cell_id`` and ``umi_count`` / ``consensus_count``.

    Examples
    --------
    >>> sa = read_spatial_vdj("V10T03-276_D1/outs", "section16-clonotypes.tsv", "section16-umi-count.tsv")  # doctest: +SKIP
    """
    if count_type not in ("umis", "reads"):
        raise ValueError(f"read_spatial_vdj: count_type must be 'umis' or 'reads', got {count_type!r}")
    if orientation not in ("auto", "spots_by_clones", "clones_by_spots"):
        raise ValueError("read_spatial_vdj: orientation must be 'auto', 'spots_by_clones' or 'clones_by_spots'")
    if not np.isfinite(min_count) or float(min_count) <= 0.0:
        raise ValueError(f"read_spatial_vdj: min_count must be > 0, got {min_count!r}")

    clones = read_receptors(clonotypes)
    if "clone_id" not in clones.columns:
        raise KeyError(
            "read_spatial_vdj: clonotypes table has no clone_id / cloneId column "
            f"(columns: {list(clones.columns)[:16]})"
        )
    clones = clones.copy()
    clones["_clone_key"] = _norm_clone_id(clones["clone_id"].to_numpy(dtype=object))
    clones = clones[clones["_clone_key"] != ""].drop_duplicates(subset=["_clone_key"], keep="first")

    mat = _load_matrix(count_matrix)
    if mat.shape[1] < 2:
        raise ValueError(f"read_spatial_vdj: count_matrix has shape {mat.shape}; expected an ID column + count columns")

    first_col = str(mat.columns[0])
    row_labels = mat.iloc[:, 0].to_numpy(dtype=object)
    col_labels = np.asarray([str(c).strip() for c in mat.columns[1:]], dtype=object)

    if orientation == "auto":
        row_bc = _barcode_share(row_labels)
        col_bc = _barcode_share(col_labels)
        if first_col.lower() in ("st_barcode", "barcode", "spot_id", "cell_id", "spatial_id") or row_bc > col_bc + 0.2:
            orient = "spots_by_clones"
        elif col_bc > row_bc + 0.2:
            orient = "clones_by_spots"
        else:
            raise ValueError(
                f"read_spatial_vdj: cannot decide count_matrix orientation (first col {first_col!r}, "
                f"row barcode share {row_bc:.1%}, col barcode share {col_bc:.1%}); pass "
                "orientation='spots_by_clones' or 'clones_by_spots'"
            )
    else:
        orient = orientation

    values = mat.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    ri, ci = np.nonzero(values >= float(min_count))
    cnt = values[ri, ci]
    if orient == "spots_by_clones":
        spot_ids = np.asarray([str(x).strip() for x in row_labels[ri]], dtype=object)
        clone_keys = _norm_clone_id(col_labels[ci])
    else:
        clone_keys = _norm_clone_id(row_labels[ri])
        spot_ids = np.asarray([str(x).strip() for x in col_labels[ci]], dtype=object)

    pairs = pd.DataFrame({"cell_id": spot_ids, "_clone_key": clone_keys, "_mat_count": cnt})
    if len(pairs) and pairs.duplicated(subset=["cell_id", "_clone_key"]).any():
        n_before = len(pairs)
        pairs = pairs.groupby(["cell_id", "_clone_key"], sort=False, as_index=False)["_mat_count"].sum()
        logger.warning(
            "read_spatial_vdj: summed %d duplicate (spot, clone) entries in count_matrix (%d -> %d)",
            n_before - len(pairs),
            n_before,
            len(pairs),
        )
    clone_meta = clones.drop(columns=["cell_id", "umi_count", "consensus_count"], errors="ignore")
    merged = pairs.merge(clone_meta, on="_clone_key", how="inner")
    n_unmatched = int(len(pairs) - len(merged))
    if n_unmatched:
        logger.warning(
            "read_spatial_vdj: %d of %d non-zero matrix entries had no matching clone_id in clonotypes",
            n_unmatched,
            len(pairs),
        )
    merged = merged.drop(columns=["_clone_key"])
    if count_type == "umis":
        merged["umi_count"] = merged.pop("_mat_count").to_numpy(dtype=float)
    else:
        merged["consensus_count"] = merged.pop("_mat_count").to_numpy(dtype=float)

    if loci is not None:
        keep_loci = {loci.upper()} if isinstance(loci, str) else {str(x).upper() for x in loci}
        merged = merged[merged["locus"].isin(keep_loci)].reset_index(drop=True)

    # long reads: the LR-SpatialVDJ matrix (PacBio HiFi) has st_barcode rows; the SR matrix (Illumina) clonotype rows
    lr = clones.attrs.get("spaclone", {}).get("io", {}).get(LR.KEY)
    if lr is None and orient == "spots_by_clones" and first_col.lower() == "st_barcode":
        lr = LR.evidence("pacbio_hifi", "LR-SpatialVDJ count matrix: 'st_barcode' rows by clone columns "
                         "(*-umi-count.tsv, PacBio HiFi; Engblom et al. 2023)")  # fmt: skip
    # Carry tidy AIRR attrs for standalone inspection or spaclone.io.read
    merged.attrs["spaclone"] = {
        "io": {
            "format": "spatial_vdj",
            "tool": f"{technology} (clonotypes + {orient} matrix)",
            "orientation": orient,
            "count_type": count_type,
            "n_records": int(len(merged)),
            "n_unmatched_entries": n_unmatched,
            "level": "clone_spot",
            "cell_ids": True,
        }
    }
    if lr is not None:
        merged.attrs["spaclone"]["io"][LR.KEY] = lr
    if gex is None:
        return merged

    from spaclone.io.paired import read as paired_read

    kw = dict(read_kwargs)
    kw.setdefault("columns", "all")
    sa = paired_read(
        gex,
        merged,
        spot_key="cell_id",
        library_id=library_id,
        technology=technology,
        **kw,
    )
    sa.meta["reader"] = "read_spatial_vdj"
    sa.meta["level"] = "clone_spot"
    sa.meta["molecule_level"] = False
    sa.meta["spatial_vdj_orientation"] = orient
    sa.meta["n_unmatched_matrix_entries"] = n_unmatched
    if lr is not None:
        sa.meta.setdefault("io", {})[LR.KEY] = lr
    sp_attrs = dict(sa.air.attrs.get("spaclone", {}))
    sp_attrs.update({"reader": "read_spatial_vdj", "level": "clone_spot", "molecule_level": False})
    sa.air.attrs["spaclone"] = sp_attrs
    if sa.gex is not None:
        gex_sp = dict(sa.gex.uns.get("spaclone", {}))
        gex_sp.update({"reader": "read_spatial_vdj", "level": "clone_spot", "molecule_level": False})
        sa.gex.uns["spaclone"] = gex_sp
    return sa
