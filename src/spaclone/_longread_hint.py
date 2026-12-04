"""Long-read receptor data: recognise them when they are read, and remind the user to preprocess them first.

Short-read records (10x / Illumina through Cell Ranger, TRUST4, MiXCR, AIRR) go straight to the analyses. Long-read
records (R2C2 or 1D nanopore, PacBio HiFi) first go through :func:`spaclone.pp.preprocess_long_read`, which removes
indels, chimeras, UMI collisions and germline SNPs before clones, SHM and trees. The readers recognise long-read data
only from documented signatures and record the evidence in their metadata; when such records have not been
preprocessed, the reader, :func:`spaclone.bcr.shm`, :func:`spaclone.bcr.hotspot_workflow` and the lineage builders
issue one :class:`LongReadDataWarning` per call. Results are never changed.
"""

from __future__ import annotations

import functools
import re
import warnings
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from spaclone._utils import SpacloneWarning

__all__ = ["LongReadDataWarning"]

#: Tutorial 10 on the documentation site: short-read vs long-read preprocessing.
TUTORIAL = "https://reynold4k.github.io/spaclone/tutorials/10_shortread_vs_longread_preprocessing.html"
#: Key of the detection record in ``meta["io"]``, ``air.attrs["spaclone"]`` and ``gex.uns["spaclone"]``.
KEY = "long_read_input"
#: Columns written by :func:`spaclone.pp.long_read_qc` / :func:`spaclone.pp.preprocess_long_read`.
_QC_COLUMNS = ("lr_pass_clone", "lr_pass_shm", "lr_pass_lineage", "lr_chimera", "lr_v_indels")
#: ``attrs["spaclone"]`` keys written by the long-read preprocessing functions.
_QC_ATTRS = ("long_read", "consensus_long_reads")
#: C3POa / R2C2 consensus read header: ``<uuid>_<avg quality>_<raw length>_<repeats>_...``.
_C3POA = re.compile(r"^>?[^_\s|]+_\d+(?:\.\d+)?_\d+_\d+(?:[_|]|$)")
#: SIRUP consensus ``sequence_id``: ``<cluster>,<spatial barcode>``.
_SIRUP_SEQID = re.compile(r"^[^,\s]+,[ACGTacgt]{10,}(?:-\d+)?$")
_MIN_SHARE = 0.8
_SAMPLE = 5000
_SCOPE: ContextVar[bool] = ContextVar("spaclone_long_read_scope", default=False)
F = TypeVar("F", bound=Callable[..., Any])


class LongReadDataWarning(SpacloneWarning):
    """Long-read receptor records were read or analysed without :func:`spaclone.pp.preprocess_long_read`.

    Issued once per call by the readers when a documented long-read signature is found (an AIR-SPACE clone table
    or C3POa ``descrsR1`` read headers: R2C2 nanopore; a SIRUP consensus AIRR table: 1D nanopore; an LR-SpatialVDJ
    ``st_barcode`` count matrix: PacBio HiFi), and by :func:`spaclone.bcr.shm`, :func:`spaclone.bcr.hotspot_workflow`
    and the lineage builders when such records skipped the preprocessing. Results are not changed. The evidence is
    in ``.technology`` and ``.evidence`` and in the reader's ``meta["io"]["long_read_input"]``.

    Silence it with ``warnings.filterwarnings("ignore", category=spaclone.LongReadDataWarning)``.
    """

    technology: str = ""
    evidence: tuple[str, ...] = ()


def evidence(technology: str, *reasons: str) -> dict[str, Any]:
    """The detection record: technology preset, the evidence and the step that is still to do."""
    return {
        "technology": technology,
        "evidence": [str(r) for r in reasons],
        "preprocessed": False,
        "next_step": f"spaclone.pp.preprocess_long_read(data, technology={technology!r})",
        "tutorial": TUTORIAL,
    }


def _sample(values: Any) -> pd.Series:
    """Up to :data:`_SAMPLE` non-empty values as stripped strings (the first ones: enough to decide a format)."""
    s = pd.Series(np.asarray(values, dtype=object)).dropna()
    s = s.iloc[: 4 * _SAMPLE].astype(str).str.strip()
    return s[s != ""].iloc[:_SAMPLE]


def _share(values: Any, pattern: re.Pattern[str]) -> tuple[float, int]:
    s = _sample(values)
    if not len(s):
        return 0.0, 0
    return float(s.str.match(pattern).mean()), int(len(s))


def detect_frame(df: pd.DataFrame) -> dict[str, Any] | None:
    """Long-read evidence from the columns of a receptor table, or ``None`` when there is none for certain.

    * ``r2c2_repeats``: written by :func:`spaclone.io.read_airspace` with ``long_read_qc=True`` (R2C2);
    * ``descrsR1`` whose values are C3POa consensus headers (R2C2 nanopore, Volden et al. 2018);
    * ``cc_bc_umi`` with ``<cluster>,<barcode>`` sequence ids: a SIRUP consensus AIRR table (1D nanopore).
    """
    if not isinstance(df, pd.DataFrame) or not len(df):
        return None
    cols = set(map(str, df.columns))
    if "r2c2_repeats" in cols:
        return evidence("r2c2", "'r2c2_repeats' column (R2C2 subread repeats, written by read_airspace)")
    if "descrsR1" in cols:
        share, n = _share(df["descrsR1"], _C3POA)
        if n and share >= _MIN_SHARE:
            racon = bool(_sample(df["descrsR1"]).str.contains("racon", case=False, regex=False).any())
            return evidence(
                "r2c2",
                f"C3POa consensus read headers in 'descrsR1' ({share:.0%} of {n:,} checked)"
                + (", racon-polished" if racon else "")
                + " (R2C2 nanopore)",
            )
    if "cc_bc_umi" in cols and "sequence_id" in cols:
        share, n = _share(df["sequence_id"], _SIRUP_SEQID)
        if n and share >= _MIN_SHARE:
            return evidence(
                "ont",
                f"SIRUP consensus AIRR table: 'cc_bc_umi' column and '<cluster>,<barcode>' sequence ids ({share:.0%} "
                f"of {n:,} checked; spAIRR-seq, 1D nanopore)",
            )
    return None


def find(meta: Any, depth: int = 0) -> dict[str, Any] | None:
    """The detection record inside reader metadata (``meta``, ``meta["io"]`` and the readers nested in it)."""
    if not isinstance(meta, Mapping) or depth > 3:
        return None
    rec = meta.get(KEY)
    if isinstance(rec, Mapping) and rec.get("technology"):
        return dict(rec)
    for v in meta.values():
        if isinstance(v, Mapping):
            found = find(v, depth + 1)
            if found is not None:
                return found
    return None


def preprocessed(air: pd.DataFrame, meta: Any = None) -> bool:
    """Whether the records have been through the long-read preprocessing (QC columns or its metadata)."""
    if any(c in air.columns for c in _QC_COLUMNS):
        return True
    sp = air.attrs.get("spaclone", {})
    if isinstance(sp, Mapping) and any(k in sp for k in _QC_ATTRS):
        return True
    return isinstance(meta, Mapping) and any(k in meta for k in _QC_ATTRS)


def _records(obj: Any) -> tuple[pd.DataFrame | None, Any]:
    """Receptor records and reader metadata of a table, a SpatialAIR or a workflow result with ``.records``."""
    if isinstance(obj, pd.DataFrame):
        return obj, None
    air = getattr(obj, "air", None)
    if isinstance(air, pd.DataFrame):
        return air, getattr(obj, "meta", None)
    rec = getattr(obj, "records", None)
    if isinstance(rec, pd.DataFrame):
        return rec, None
    return None, None


def input_evidence(obj: Any) -> dict[str, Any] | None:
    """Evidence that ``obj`` holds long-read records that skipped the preprocessing, else ``None``."""
    air, meta = _records(obj)
    if air is None or not len(air) or preprocessed(air, meta):
        return None
    sp = air.attrs.get("spaclone", {})
    rec = sp.get(KEY) if isinstance(sp, Mapping) else None
    if isinstance(rec, Mapping) and rec.get("technology"):
        return dict(rec)
    return find(meta) or detect_frame(air)


def _message(where: str, rec: Mapping[str, Any], *, analysis: bool) -> str:
    tech = rec.get("technology", "auto")
    what = {"r2c2": "R2C2 nanopore", "ont": "1D nanopore", "pacbio_hifi": "PacBio HiFi"}.get(tech, "long-read")
    ev = "; ".join(rec.get("evidence", ())) or "a long-read signature"
    lead = (
        f"{where}: long-read receptor records ({what}; evidence: {ev}) that skipped spaclone.pp.preprocess_long_read"
        if analysis
        else f"{where}: long-read receptor data ({what}; evidence: {ev}), not yet preprocessed"
    )
    return (
        f"{lead}. Long reads carry indels, chimeras, UMI collisions and germline SNPs that short-read rules do not "
        f"remove: run spaclone.pp.preprocess_long_read(data, technology={tech!r}) before clones, SHM and trees "
        f"(tutorial 10: {TUTORIAL}). Silence: warnings.filterwarnings('ignore', "
        "category=spaclone.LongReadDataWarning)."
    )


def _warn(where: str, rec: Mapping[str, Any], *, analysis: bool, stacklevel: int) -> None:
    w = LongReadDataWarning(_message(where, rec, analysis=analysis))
    w.technology = str(rec.get("technology", ""))
    w.evidence = tuple(rec.get("evidence", ()))
    warnings.warn(w, stacklevel=stacklevel + 1)


def _h5_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "technology": str(rec.get("technology", "")),
        "evidence": [str(e) for e in rec.get("evidence", ())],
        "preprocessed": bool(rec.get("preprocessed", False)),
        "next_step": str(rec.get("next_step", "")),
        "tutorial": str(rec.get("tutorial", TUTORIAL)),
    }


def _after_read(out: Any, where: str) -> None:
    """Gather the detection record of a reader's result into one place each, and warn when it is not preprocessed."""
    air, meta = _records(out)
    if air is None:
        return
    sp = air.attrs.get("spaclone")
    rec = sp.get(KEY) if isinstance(sp, Mapping) else None
    if not (isinstance(rec, Mapping) and rec.get("technology")):
        rec = find(meta) or find(sp) or detect_frame(air)
    if rec is None:
        return
    rec = dict(rec)
    done = preprocessed(air, meta)
    rec["preprocessed"] = done
    air.attrs["spaclone"] = {**(dict(sp) if isinstance(sp, Mapping) else {}), KEY: rec}
    if isinstance(meta, dict):
        io = meta.get("io")
        if isinstance(io, dict):
            io[KEY] = rec
        else:
            meta[KEY] = rec
    gex = getattr(out, "gex", None)
    uns = getattr(gex, "uns", None)
    if uns is not None:
        uns["spaclone"] = {**dict(uns.get("spaclone", {}) or {}), KEY: _h5_record(rec)}
    if not done and len(air):
        _warn(where, rec, analysis=False, stacklevel=3)


def reader(where: str) -> Callable[[F], F]:
    """Decorate a public reader: after the outermost reader returns, warn once for unpreprocessed long-read data."""

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if _SCOPE.get():
                return fn(*args, **kwargs)
            token = _SCOPE.set(True)
            try:
                out = fn(*args, **kwargs)
            finally:
                _SCOPE.reset(token)
            _after_read(out, where)
            return out

        return wrapper  # type: ignore[return-value]

    return deco


def analysis(where: str) -> Callable[[F], F]:
    """Decorate an analysis of mutations or lineages: warn once when its input skipped the long-read preprocessing."""

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if _SCOPE.get():
                return fn(*args, **kwargs)
            rec = input_evidence(args[0]) if args else None
            if rec is not None:
                _warn(where, rec, analysis=True, stacklevel=2)
            token = _SCOPE.set(True)
            try:
                return fn(*args, **kwargs)
            finally:
                _SCOPE.reset(token)

        return wrapper  # type: ignore[return-value]

    return deco
