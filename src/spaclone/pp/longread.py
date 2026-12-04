"""Long-read spatial BCR and TCR preprocessing: QC, consensus, SNP masking and bleedover collapsing.

Short-read single-cell and assembled-contig rules assume substitutions are rare, full-length V regions are always
present, and a strict ``productive`` flag cleanly separates functional from non-functional rearrangements. Long-read
spatial immune-receptor data (R2C2/ONT AIR-SPACE, ONT/PacBio spAIRR-seq / SIRUP / LongAIRR, PacBio HiFi Spatial VDJ)
violate all three assumptions:

1. **Indel-correlated error bursts & hidden V-region frameshifts**: nanopore and low-pass R2C2 reads suffer homopolymer
   indels that leave ``aaSeqCDR3`` intact while introducing frameshifts (``_``) or stop codons (``*``) in FR1–FR3 and
   10–18x inflated false-positive V substitutions.
2. **Short-UMI collisions vs sequencing errors**: on high-expression plasma-cell spots, 7–8 nt UMIs collide across
   distinct rearrangements while PCR/sequencing copies of the same molecule differ by 1–2 errors. Clustering reads
   *within* ``(spot_id, umi, locus)`` by sequence identity (as in SIRUP) separates UMI collisions while pooling copies
   of the same molecule for consensus calling.
3. **5'-truncated 3'-captured reads & intramolecular consensus**: 3'-anchored spatial capture (Curio Seeker, Visium
   3'/HD) yields median V alignments of 110–150 nt; hard full-length V (>= 250 nt) or ``min_consensus_count >= 2``
   floors meant for unpolished 1D ONT reads wipe out >90% of already-polished R2C2/HiFi molecules.
4. **Reference-strain germline polymorphisms**: aligning inbred-strain data (e.g. C57BL/6) to mixed-strain reference
   databases turns strain SNPs into apparent SHM and can falsely trigger sliding-window chimera filters unless
   germline SNPs are masked *before* chimera detection.

This module provides modular, pure-Python building blocks and a single entry point :func:`preprocess_long_read`
supporting both MiXCR alignment tables (AIR-SPACE, Spatial VDJ, Stereo-XCR LR) and AIRR/IgBLAST tables (SIRUP,
LongAIRR, Change-O), for both BCR (``IGH``, ``IGK``, ``IGL``) and TCR (``TRA``, ``TRB``, ``TRG``, ``TRD``).

References
----------
Melton et al. 2026, doi:10.64898/2026.11.28.768937 (SIRUP: two-stage UMI + spatial consensus, gap QC, neighbor
bleedover collapsing); Schuck et al. 2026, doi:10.64898/2026.06.22.733709 (LongAIRR); Jiang et al. 2026,
doi:10.1073/pnas.2504742123 (AIR-SPACE R2C2 spatial BCR/TCR); Volden et al. 2018, doi:10.1073/pnas.1806447115 (R2C2
and C3POa); Gupta et al. 2015, doi:10.1093/bioinformatics/btv359 (SHazaM sliding-window chimera filter); Collins et al.
2015, doi:10.1098/rstb.2014.0236 and Jackson et al. 2022, doi:10.3389/fimmu.2022.888555 (mouse IGHV strain
polymorphisms).
"""

from __future__ import annotations

import difflib
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from spaclone import _schema as S
from spaclone.io._container import SpatialAIR
from spaclone.io.mixcr import _mutations as _mixcr_mutations
from spaclone.pp.clones import gene_name
from spaclone.pp.validity import is_valid_junction

__all__ = [
    "LongReadResult",
    "collapse_neighbor_bleedover",
    "consensus_long_reads",
    "discover_germline_snps",
    "long_read_qc",
    "mask_germline_snps",
    "parse_c3poa_header",
    "preprocess_long_read",
]

logger = logging.getLogger("spaclone")

_ACGT = frozenset("ACGT")
_FR_AA_COLS = ("aaSeqFR1", "aaSeqCDR1", "aaSeqFR2", "aaSeqCDR2", "aaSeqFR3")
_GAP_RUN = re.compile(r"[.-]+")
_OPEN_GAP = re.compile(r"^[.-]+")
_EDIT_DIST_INT = re.compile(r"\d+")


@dataclass(frozen=True, repr=False)
class LongReadResult:
    """Output of :func:`preprocess_long_read`.

    Attributes
    ----------
    air
        Preprocessed receptor table with standardized ``lr_*`` QC columns, updated consensus counts,
        germline-SNP-masked alignments (when enabled) and task-stratified pass flags (``lr_pass_clone``,
        ``lr_pass_shm``, ``lr_pass_lineage``).
    gex
        Transcriptome ``AnnData`` when a :class:`~spaclone.io.SpatialAIR` was passed, else ``None``.
    report
        Step-by-step retention table (``step``, ``rule``, ``records``, ``spots``, ``clones``, ``removed``).
    snps
        Table of empirically discovered (or supplied) germline SNPs masked from V alignments.
    params
        Scalar parameters and summary counts of the run.
    """

    air: pd.DataFrame
    gex: Any = None
    report: pd.DataFrame = field(default_factory=pd.DataFrame)
    snps: pd.DataFrame = field(default_factory=pd.DataFrame)
    params: dict[str, Any] = field(default_factory=dict)
    _source_meta: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_spatial_air(self) -> SpatialAIR:
        """Wrap ``air`` and ``gex`` back into a :class:`~spaclone.io.SpatialAIR`."""
        meta = {**self._source_meta, **dict(self.air.attrs.get("spaclone", {}))}
        meta.setdefault("source_unit", "micrometre")
        meta.setdefault("um_per_unit", 1.0)
        return SpatialAIR(air=self.air, gex=self.gex, meta=meta)

    def __repr__(self) -> str:
        n = len(self.air)
        n_shm = int(self.air["lr_pass_shm"].sum()) if "lr_pass_shm" in self.air.columns else 0
        tech = self.params.get("technology_used", self.params.get("technology", "auto"))
        return (
            f"LongReadResult({n:,} records, {n_shm:,} SHM-evaluable, "
            f"{len(self.snps)} germline SNPs masked, technology={tech!r})"
        )


# --------------------------------------------------------------------------------------------- low-level helpers


def parse_c3poa_header(headers: Sequence[Any] | pd.Series) -> pd.DataFrame:
    """Parse C3POa / R2C2 FASTA description headers (such as AIR-SPACE ``descrsR1``).

    C3POa consensus headers follow ``><uuid>_<avg_qual>_<raw_len>_<repeats>_...[_racon]|<id>``.
    Unparseable or missing headers return NaN for numeric fields and ``False`` for ``lr_is_polished``.

    Parameters
    ----------
    headers
        Sequence or Series of FASTA header strings.

    Returns
    -------
    pandas.DataFrame
        Columns ``lr_read_qual`` (float), ``lr_raw_length`` (float), ``lr_subread_count`` (float) and
        ``lr_is_polished`` (bool, true when ``racon`` or ``medaka`` appears in the header).

    Examples
    --------
    >>> df = parse_c3poa_header([">u1_28.3_3519_5_780_528_racon|10", ">u2_24.1_2000_0_1200_900|11", None])
    >>> df["lr_subread_count"].tolist()[:2]
    [5.0, 0.0]
    >>> df["lr_is_polished"].tolist()
    [True, False, False]
    """
    n = len(headers)
    qual = np.full(n, np.nan, dtype=float)
    rlen = np.full(n, np.nan, dtype=float)
    reps = np.full(n, np.nan, dtype=float)
    pol = np.zeros(n, dtype=bool)
    vals = headers.to_numpy(dtype=object) if isinstance(headers, pd.Series) else list(headers)
    for i, s in enumerate(vals):
        if not isinstance(s, str) or not s:
            continue
        head = s.split("|", 1)[0].lstrip(">")
        low = head.lower()
        pol[i] = ("racon" in low) or ("medaka" in low)
        parts = head.split("_")
        if len(parts) >= 4:
            try:
                qual[i] = float(parts[1])
                rlen[i] = float(parts[2])
                reps[i] = float(parts[3])
            except ValueError:
                pass
    idx = headers.index if isinstance(headers, pd.Series) else pd.RangeIndex(n)
    return pd.DataFrame(
        {
            "lr_read_qual": qual,
            "lr_raw_length": rlen,
            "lr_subread_count": reps,
            "lr_is_polished": pol,
        },
        index=idx,
    )


def _parse_mixcr_first(val: Any) -> tuple[int, int, int, int, int, int, tuple[tuple[int, str, str], ...], int, str]:
    """Parse first hit of a MiXCR alignment string into coordinates, indels and substitutions."""
    if not isinstance(val, str) or not val:
        return (0, 0, 0, 0, 0, 0, (), 0, "")
    first = val.split(";", 1)[0]
    parts = first.split("|")
    if len(parts) < 6:
        return (0, 0, 0, 0, 0, 0, (), 0, "")
    try:
        r0, r1, rlen = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return (0, 0, 0, 0, 0, 0, (), 0, "")
    muts = parts[5]
    if not muts:
        return (r0, r1, rlen, max(0, r1 - r0), 0, 0, (), 0, first)
    ev = _mixcr_mutations(muts)
    subs: list[tuple[int, str, str]] = []
    del_pos: list[int] = []
    ins_pos: list[int] = []
    for kind, pos, ref, alt in ev:
        if kind == "S":
            if ref in _ACGT and alt in _ACGT:
                subs.append((pos, ref, alt))
        elif kind == "D":
            del_pos.append(pos)
        else:
            ins_pos.append(pos)
    n_indels = len(del_pos) + len(ins_pos)
    max_indel = 0
    if del_pos:
        sd = sorted(del_pos)
        run = 1
        for a, b in zip(sd, sd[1:], strict=False):
            if b == a + 1:
                run += 1
            else:
                if run > max_indel:
                    max_indel = run
                run = 1
        if run > max_indel:
            max_indel = run
    if ins_pos:
        # MiXCR writes one I<pos><base> token per inserted nucleotide at the same reference anchor position
        ins_runs = Counter(ins_pos)
        max_ins = max(ins_runs.values())
        if max_ins > max_indel:
            max_indel = max_ins
    aligned = max(0, (r1 - r0) - len(del_pos))
    return (r0, r1, rlen, aligned, len(subs), n_indels, tuple(subs), max_indel, first)


def _format_mixcr_subs_only(
    first_hit: str,
    keep_subs: Sequence[tuple[int, str, str]],
    *,
    keep_indels: bool = True,
) -> str:
    """Rewrite the mutation field of a MiXCR alignment string with updated substitutions."""
    if not first_hit:
        return ""
    parts = first_hit.split("|")
    if len(parts) < 6:
        return first_hit
    tokens: list[tuple[int, int, str]] = []
    for pos, ref, alt in keep_subs:
        tokens.append((pos, 0, f"S{ref}{pos}{alt}"))
    if keep_indels and parts[5]:
        for kind, pos, ref, alt in _mixcr_mutations(parts[5]):
            if kind == "D":
                tokens.append((pos, 1, f"D{ref}{pos}"))
            elif kind == "I":
                tokens.append((pos, 2, f"I{pos}{alt}"))
            elif kind == "S" and (ref not in _ACGT or alt not in _ACGT):
                tokens.append((pos, 0, f"S{ref}{pos}{alt}"))
    tokens.sort(key=lambda t: (t[0], t[1]))
    parts[5] = "".join(t[2] for t in tokens)
    return "|".join(parts)


def _has_chimera_burst(positions: Sequence[int], *, mut_thresh: int = 6, window: int = 10) -> bool:
    """SIRUP / SHazaM ``slideWindowDb`` rule: >= ``mut_thresh`` substitutions within ``window`` nt."""
    if len(positions) < mut_thresh:
        return False
    spos = sorted(positions)
    span = mut_thresh - 1
    for i in range(len(spos) - span):
        if spos[i + span] - spos[i] < window:
            return True
    return False


def _airr_gap_and_indel_metrics(
    seq_aln: Any,
    germ_aln: Any,
) -> tuple[int, int, int, int, int, tuple[tuple[int, str, str], ...], int, int]:
    """From paired AIRR alignment strings return (aligned_nt, n_indels, max_indel, open_gap, max_gap, subs, g_start, g_end)."""
    if not isinstance(seq_aln, str) or not seq_aln:
        return (0, 0, 0, 0, 0, (), 0, 0)
    m_open = _OPEN_GAP.match(seq_aln)
    open_gap = m_open.end() if m_open else 0
    runs = _GAP_RUN.findall(seq_aln)
    max_gap = max((len(r) for r in runs), default=0)
    if not isinstance(germ_aln, str) or not germ_aln:
        ungapped = len(seq_aln.replace("-", "").replace(".", ""))
        return (ungapped, 0, 0, open_gap, max_gap, (), 0, ungapped)
    w = min(len(seq_aln), len(germ_aln))
    q = seq_aln[:w].upper()
    g = germ_aln[:w].upper()
    # Leading / trailing missing coverage in seq_aln is 5'/3' truncation, NOT an internal indel
    first_q = next((i for i, ch in enumerate(q) if ch not in "-."), w)
    last_q = next((i for i in range(w - 1, -1, -1) if q[i] not in "-."), -1)
    aligned = 0
    n_indels = 0
    max_indel = 0
    cur_del = 0
    cur_ins = 0
    subs: list[tuple[int, str, str]] = []
    g_pos = 0
    g_start: int | None = None
    g_end = 0
    for i in range(w):
        qc, gc = q[i], g[i]
        q_gap = qc in "-."
        g_gap = gc in "-."
        if not g_gap:
            g_pos += 1
        if i < first_q or i > last_q:
            continue
        if not q_gap and not g_gap:
            if cur_del > max_indel:
                max_indel = cur_del
            if cur_ins > max_indel:
                max_indel = cur_ins
            cur_del = cur_ins = 0
            if qc in _ACGT and gc in _ACGT:
                if g_start is None:
                    g_start = g_pos - 1
                g_end = g_pos
                aligned += 1
                if qc != gc:
                    subs.append((g_pos - 1, gc, qc))
        elif q_gap and not g_gap:
            # Deletion in query relative to germline (ignore IMGT '.' padding where both are '.')
            if qc == "-":
                n_indels += 1
                cur_del += 1
                if cur_ins > max_indel:
                    max_indel = cur_ins
                cur_ins = 0
        elif not q_gap and g_gap:
            # Insertion in query relative to germline
            if gc == "-":
                n_indels += 1
                cur_ins += 1
                if cur_del > max_indel:
                    max_indel = cur_del
                cur_del = 0
    max_indel = max(max_indel, cur_del, cur_ins)
    return (aligned, n_indels, max_indel, open_gap, max_gap, tuple(subs), 0 if g_start is None else g_start, g_end)


def _non_n_prop(seqs: Sequence[Any]) -> np.ndarray:
    out = np.full(len(seqs), np.nan, dtype=float)
    for i, s in enumerate(seqs):
        if not isinstance(s, str):
            continue
        clean = s.upper().replace("-", "").replace(".", "")
        if not clean:
            continue
        out[i] = sum(c in _ACGT for c in clean) / len(clean)
    return out


def _as_bool(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series):
        v = series.to_numpy(dtype=float)
        return np.isfinite(v) & (v != 0)
    return series.astype("string").str.strip().str.upper().isin(["T", "TRUE", "1", "Y", "YES"]).fillna(False).to_numpy()


def _isotype_class(air: pd.DataFrame, c_key: str = S.C_CALL) -> np.ndarray:
    if "isotype" in air.columns:
        raw = air["isotype"].astype("string").fillna("").str.upper().to_numpy()
    elif c_key in air.columns:
        raw = air[c_key].astype("string").fillna("").str.upper().to_numpy()
    else:
        return np.full(len(air), "unknown", dtype=object)
    out = np.full(len(air), "unknown", dtype=object)
    for i, s in enumerate(raw):
        if s.startswith(("IGHM", "IGM")):
            out[i] = "IgM"
        elif s.startswith(("IGHD", "IGD")):
            out[i] = "IgD"
        elif s.startswith(("IGHG", "IGG")):
            out[i] = "IgG"
        elif s.startswith(("IGHA", "IGA")):
            out[i] = "IgA"
        elif s.startswith(("IGHE", "IGE")):
            out[i] = "IgE"
    return out


def _airr_germline_offset(seq_aln: Any, germ_aln: Any, v_germline_start: int) -> int:
    """0-based germline coordinate of the first germline base in ``germ_aln`` without double-counting IMGT leading gaps."""
    g_target = max(0, int(v_germline_start) - 1)
    if g_target == 0 or not isinstance(seq_aln, str) or not isinstance(germ_aln, str):
        return g_target
    w = min(len(seq_aln), len(germ_aln))
    first_q = next((i for i in range(w) if seq_aln[i] not in "-."), w)
    g_prefix = sum(1 for c in germ_aln[:first_q] if c not in "-.")
    return max(0, g_target - g_prefix)


def _overlap_identity(a: str, b: str, *, min_id: float = 0.0) -> float:
    """Indel- and overhang-tolerant semiglobal overlap identity between two receptor sequences.

    Uses an O(L) 3'-anchored exact suffix fast path when both reads share the same 3' end without indels, and falls
    back to semiglobal matching blocks (``difflib.SequenceMatcher``) when a 1-bp indel or 3' length overhang shifts
    the suffix frame.
    """
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    m = min(la, lb)
    sa, sb = a[-m:], b[-m:]
    suf = sum(x == y for x, y in zip(sa, sb, strict=True)) / m
    if min_id > 0.0 and suf >= min_id:
        return suf
    short, long_s = (a, b) if la <= lb else (b, a)
    sm = difflib.SequenceMatcher(None, short, long_s, autojunk=False)
    blocks = [blk for blk in sm.get_matching_blocks() if blk.size > 0]
    if not blocks:
        return suf
    matched = sum(blk.size for blk in blocks)
    first, last = blocks[0], blocks[-1]
    lead = min(first.a, first.b)
    trail = min(len(short) - (last.a + last.size), len(long_s) - (last.b + last.size))
    ov_a = (last.a + last.size - first.a) + lead + trail
    ov_b = (last.b + last.size - first.b) + lead + trail
    ov = max(ov_a, ov_b, 1)
    min_ov = min(len(short), max(20, int(0.5 * len(short))))
    if ov < min_ov:
        return min(suf, matched / min_ov)
    return max(suf, matched / ov)


def _suffix_identity(a: str, b: str) -> float:
    """Backwards-compatible alias for :func:`_overlap_identity`."""
    return _overlap_identity(a, b)


def _consensus_nucleotide_sequence(
    seqs: Sequence[str],
    weights: Sequence[float],
    freq: float = 0.51,
    *,
    anchor: str | None = None,
) -> str:
    """Alignment-anchored weighted base-level consensus sequence across reads of one cluster (pure Python)."""
    valid = [(s.upper(), float(w)) for s, w in zip(seqs, weights, strict=True) if isinstance(s, str) and s]
    if not valid:
        return ""
    if len(valid) == 1:
        return valid[0][0]
    ref = anchor.upper() if (isinstance(anchor, str) and anchor) else max(valid, key=lambda sw: (len(sw[0]), sw[1]))[0]
    L = len(ref)
    votes: list[dict[str, float]] = [{} for _ in range(L)]
    tot = np.zeros(L, dtype=float)
    for s, w in valid:
        if len(s) == L and s == ref:
            for i, ch in enumerate(s):
                if ch in _ACGT:
                    votes[i][ch] = votes[i].get(ch, 0.0) + w
                    tot[i] += w
            continue
        sm = difflib.SequenceMatcher(None, ref, s, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    ch = s[j1 + k]
                    if ch in _ACGT:
                        idx = i1 + k
                        votes[idx][ch] = votes[idx].get(ch, 0.0) + w
                        tot[idx] += w
            elif tag == "replace" and (i2 - i1) == (j2 - j1):
                for k in range(i2 - i1):
                    ch = s[j1 + k]
                    if ch in _ACGT:
                        idx = i1 + k
                        votes[idx][ch] = votes[idx].get(ch, 0.0) + w
                        tot[idx] += w
    chars: list[str] = []
    for i in range(L):
        if tot[i] <= 0.0 or not votes[i]:
            chars.append(ref[i] if ref[i] in _ACGT else "N")
        else:
            best_b, best_w = max(votes[i].items(), key=lambda kv: (kv[1], -ord(kv[0])))
            chars.append(best_b if (best_w / tot[i]) >= freq else "N")
    return "".join(chars)


def _polish_airr_pair_with_votes(
    qv: Any,
    gv: Any,
    g0: int,
    votes: dict[int, dict[str, float]],
    cov: dict[int, float],
    *,
    consensus_freq: float,
    min_cov: float = 0.0,
) -> str | Any:
    """Rewrite an AIRR query alignment string in germline coordinate register from weighted base votes."""
    if not isinstance(qv, str) or not isinstance(gv, str) or not qv or not gv:
        return qv
    ql = list(qv)
    w = min(len(ql), len(gv))
    pos_g = g0
    for k in range(w):
        gc = gv[k].upper()
        if gc not in "-.":
            qc = ql[k].upper()
            if qc in _ACGT:
                c_w = cov.get(pos_g, 0.0)
                if c_w > 0.0 and c_w >= min_cov:
                    vmap = votes.get(pos_g)
                    if vmap:
                        best_b, best_w = max(vmap.items(), key=lambda kv: (kv[1], 1 if kv[0] == gc else 0, -ord(kv[0])))
                        if (best_w / c_w) >= consensus_freq:
                            ql[k] = best_b
                        elif gc in _ACGT:
                            # No single variant reached consensus_freq: revert unconfirmed substitution to germline
                            ql[k] = gc
            pos_g += 1
    return "".join(ql)


# --------------------------------------------------------------------------------------------- 1. QC metrics


def long_read_qc(
    air: pd.DataFrame,
    *,
    mixcr_v_alignment: str = "v_alignment_mixcr",
    mixcr_j_alignment: str = "j_alignment_mixcr",
    mixcr_c_alignment: str = "c_alignment_mixcr",
    sequence_key: str = "vdj_sequence",
    sequence_alignment: str = "v_sequence_alignment",
    germline_alignment: str = "v_germline_alignment",
    j_sequence_alignment: str = "j_sequence_alignment",
    full_alignment: str = "sequence_alignment",
    header_key: str = "descrsR1",
    junction_key: str = S.JUNCTION_AA,
    productive_key: str = S.PRODUCTIVE,
    chimera_mut_thresh: int = 6,
    chimera_window: int = 10,
) -> pd.DataFrame:
    """Compute standardized long-read quality metrics for MiXCR or AIRR receptor tables.

    Works seamlessly on both MiXCR-derived long-read tables (AIR-SPACE, Spatial VDJ, Stereo-XCR LR) and
    IgBLAST/Change-O AIRR tables (SIRUP, LongAIRR). Adds SIRUP-compatible alignment gap metrics
    (``lr_opening_gap_length``, ``lr_max_gap_length``, ``lr_non_N_prop``), long-read indel and coverage counts
    (``lr_v_aligned_nt``, ``lr_j_aligned_nt``, ``lr_v_indels``, ``lr_v_max_indel``), full-V(D)J productivity
    (``lr_full_productive``, checking FR1–FR3 frameshifts/stops in addition to CDR3), constant-region error rate
    (``lr_c_error_rate``, ``lr_c_indels``), C3POa/R2C2 subread consensus metadata (``lr_subread_count``,
    ``lr_read_qual``, ``lr_is_polished``) and sliding-window PCR chimera flags (``lr_chimera``).

    Parameters
    ----------
    air
        Receptor table (read-level or molecule-level).
    mixcr_v_alignment, mixcr_j_alignment, mixcr_c_alignment
        MiXCR alignment columns (used automatically when ``mixcr_v_alignment`` is present).
    sequence_key
        Ungapped nucleotide sequence column (falls back to ``"sequence"`` if absent).
    sequence_alignment, germline_alignment, j_sequence_alignment, full_alignment
        AIRR alignment columns (used when ``mixcr_v_alignment`` is absent).
    header_key
        Optional column holding C3POa/R2C2 FASTA descriptions (e.g. ``"descrsR1"``).
    junction_key, productive_key
        Junction amino-acid and productive flag columns.
    chimera_mut_thresh, chimera_window
        Sliding-window chimera criterion (SHazaM ``slideWindowDb`` / SIRUP default: >= 6 substitutions in < 10 nt).

    Returns
    -------
    pandas.DataFrame
        A copy of ``air`` with ``lr_*`` QC columns added.
    """
    if not isinstance(air, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame, got {type(air).__name__}")
    out = air.copy()
    n = len(out)
    use_mixcr = mixcr_v_alignment in out.columns

    v_aligned = np.zeros(n, dtype=np.int64)
    j_aligned = np.zeros(n, dtype=np.int64)
    v_indels = np.zeros(n, dtype=np.int64)
    v_max_indel = np.zeros(n, dtype=np.int64)
    v_subs_n = np.zeros(n, dtype=np.int64)
    open_gap = np.zeros(n, dtype=np.int64)
    max_gap = np.zeros(n, dtype=np.int64)
    chimera = np.zeros(n, dtype=bool)

    if use_mixcr:
        vvals = out[mixcr_v_alignment].to_numpy(dtype=object)
        for i, v in enumerate(vvals):
            r0, _r1, _rlen, al, nsub, nind, subs, mind, _ = _parse_mixcr_first(v)
            v_aligned[i] = al
            v_subs_n[i] = nsub
            v_indels[i] = nind
            v_max_indel[i] = mind
            open_gap[i] = r0
            max_gap[i] = max(r0, mind)
            if nsub >= chimera_mut_thresh:
                chimera[i] = _has_chimera_burst(
                    [p for p, _, _ in subs], mut_thresh=chimera_mut_thresh, window=chimera_window
                )
        if mixcr_j_alignment in out.columns:
            jvals = out[mixcr_j_alignment].to_numpy(dtype=object)
            for i, jv in enumerate(jvals):
                j_aligned[i] = _parse_mixcr_first(jv)[3]
    elif sequence_alignment in out.columns:
        qvals = out[sequence_alignment].to_numpy(dtype=object)
        gvals = (
            out[germline_alignment].to_numpy(dtype=object)
            if germline_alignment in out.columns
            else np.full(n, None, dtype=object)
        )
        for i, (qv, gv) in enumerate(zip(qvals, gvals, strict=True)):
            al, nind, mind, og, mg, subs, _, _ = _airr_gap_and_indel_metrics(qv, gv)
            v_aligned[i] = al
            v_subs_n[i] = len(subs)
            v_indels[i] = nind
            v_max_indel[i] = mind
            open_gap[i] = og
            max_gap[i] = mg
            if len(subs) >= chimera_mut_thresh:
                chimera[i] = _has_chimera_burst(
                    [p for p, _, _ in subs], mut_thresh=chimera_mut_thresh, window=chimera_window
                )
        if full_alignment in out.columns:
            fvals = out[full_alignment].to_numpy(dtype=object)
            for i, fv in enumerate(fvals):
                if isinstance(fv, str) and fv:
                    mo = _OPEN_GAP.match(fv)
                    open_gap[i] = mo.end() if mo else 0
                    runs = _GAP_RUN.findall(fv)
                    max_gap[i] = max((len(r) for r in runs), default=0)
        if j_sequence_alignment in out.columns:
            jvals = out[j_sequence_alignment].to_numpy(dtype=object)
            for i, jv in enumerate(jvals):
                if isinstance(jv, str) and jv:
                    j_aligned[i] = len(jv.replace("-", "").replace(".", ""))
    elif full_alignment in out.columns:
        fvals = out[full_alignment].to_numpy(dtype=object)
        gvals = (
            out["germline_alignment"].to_numpy(dtype=object)
            if "germline_alignment" in out.columns
            else np.full(n, None, dtype=object)
        )
        for i, (fv, gv) in enumerate(zip(fvals, gvals, strict=True)):
            al, nind, mind, og, mg, subs, _, _ = _airr_gap_and_indel_metrics(fv, gv)
            v_aligned[i] = al
            v_subs_n[i] = len(subs)
            v_indels[i] = nind
            v_max_indel[i] = mind
            open_gap[i] = og
            max_gap[i] = mg
            if len(subs) >= chimera_mut_thresh:
                chimera[i] = _has_chimera_burst(
                    [p for p, _, _ in subs], mut_thresh=chimera_mut_thresh, window=chimera_window
                )
        if j_sequence_alignment in out.columns:
            jvals = out[j_sequence_alignment].to_numpy(dtype=object)
            for i, jv in enumerate(jvals):
                if isinstance(jv, str) and jv:
                    j_aligned[i] = len(jv.replace("-", "").replace(".", ""))

    # Constant-region zero-SHM internal error sensor
    c_err = np.full(n, np.nan, dtype=float)
    c_indels = np.zeros(n, dtype=np.int64)
    if mixcr_c_alignment in out.columns:
        cvals = out[mixcr_c_alignment].to_numpy(dtype=object)
        for i, cv in enumerate(cvals):
            r0, r1, _rlen, _al, nsub, nind, _subs, _mind, _ = _parse_mixcr_first(cv)
            span = max(0, r1 - r0)
            if span > 0:
                c_err[i] = (nsub + nind) / span
                c_indels[i] = nind

    # Non-N nucleotide proportion (SIRUP addSequenceQualityMetrics)
    seq_col = sequence_key if sequence_key in out.columns else ("sequence" if "sequence" in out.columns else None)
    if seq_col is not None:
        non_n = _non_n_prop(out[seq_col].to_numpy(dtype=object))
    elif full_alignment in out.columns:
        non_n = _non_n_prop(out[full_alignment].to_numpy(dtype=object))
    else:
        non_n = np.full(n, np.nan, dtype=float)

    # Subread consensus metadata (C3POa/R2C2)
    if "r2c2_repeats" in out.columns:
        subreads = pd.to_numeric(out["r2c2_repeats"], errors="coerce").to_numpy(dtype=float)
        rqual = (
            pd.to_numeric(out["r2c2_qual"], errors="coerce").to_numpy(dtype=float)
            if "r2c2_qual" in out.columns
            else np.full(n, np.nan)
        )
        polished = _as_bool(out["is_racon"]) if "is_racon" in out.columns else np.zeros(n, dtype=bool)
    elif header_key in out.columns:
        parsed_h = parse_c3poa_header(out[header_key])
        subreads = parsed_h["lr_subread_count"].to_numpy(dtype=float)
        rqual = parsed_h["lr_read_qual"].to_numpy(dtype=float)
        polished = parsed_h["lr_is_polished"].to_numpy(dtype=bool)
    else:
        subreads = np.full(n, np.nan, dtype=float)
        rqual = np.full(n, np.nan, dtype=float)
        polished = np.zeros(n, dtype=bool)

    # Full-V(D)J productive check: valid IMGT CDR3 AND no stops/frameshifts in FR1-FR3 AND productive flag
    valid_cdr3 = (
        np.asarray(is_valid_junction(out[junction_key]), dtype=bool)
        if junction_key in out.columns
        else np.ones(n, dtype=bool)
    )
    prod_flag = _as_bool(out[productive_key]) if productive_key in out.columns else np.ones(n, dtype=bool)
    if "full_vdj_productive" in out.columns:
        full_prod = valid_cdr3 & _as_bool(out["full_vdj_productive"])
    else:
        bad_v = np.zeros(n, dtype=bool)
        for col in _FR_AA_COLS:
            if col in out.columns:
                s = out[col].astype("string").fillna("")
                s = s.where(s != "region_not_covered", "")
                bad_v |= s.str.contains(r"[*_]", regex=True).to_numpy(dtype=bool)
        # Also honor AIRR v_frameshift / stop_codon / vj_in_frame columns when present
        if "v_frameshift" in out.columns:
            bad_v |= _as_bool(out["v_frameshift"])
        if "stop_codon" in out.columns:
            bad_v |= _as_bool(out["stop_codon"])
        if "vj_in_frame" in out.columns:
            in_fr = out["vj_in_frame"]
            has_val = in_fr.notna().to_numpy(dtype=bool)
            bad_v |= has_val & ~_as_bool(in_fr)
        full_prod = valid_cdr3 & prod_flag & (~bad_v)

    out["lr_v_aligned_nt"] = v_aligned
    out["lr_j_aligned_nt"] = j_aligned
    out["lr_v_substitutions"] = v_subs_n
    out["lr_v_indels"] = v_indels
    out["lr_v_max_indel"] = v_max_indel
    out["lr_opening_gap_length"] = open_gap
    out["lr_max_gap_length"] = max_gap
    out["lr_non_N_prop"] = non_n
    out["lr_c_error_rate"] = c_err
    out["lr_c_indels"] = c_indels
    out["lr_subread_count"] = subreads
    out["lr_read_qual"] = rqual
    out["lr_is_polished"] = polished
    out["lr_full_productive"] = full_prod
    out["lr_chimera"] = chimera
    return out


# --------------------------------------------------------------------------------------------- 2. Germline SNP masking


def discover_germline_snps(
    air: pd.DataFrame,
    *,
    min_covering_clones: int = 5,
    min_freq: float = 0.50,
    min_v_aligned_nt: int = 100,
    max_v_indels: int = 0,
    control_loci: Sequence[str] = ("TRA", "TRB", "TRG", "TRD"),
    unswitched_isotypes: Sequence[str] = ("IgM", "IgD"),
    include_light_controls: bool = True,
    light_min_covering_clones: int = 8,
    light_min_freq: float = 0.65,
    naive_libraries: Sequence[str] | None = None,
    mixcr_v_alignment: str = "v_alignment_mixcr",
    sequence_alignment: str = "v_sequence_alignment",
    germline_alignment: str = "v_germline_alignment",
    v_key: str = S.V_CALL,
    j_key: str = S.J_CALL,
    locus_key: str = S.LOCUS,
    junction_key: str = S.JUNCTION_AA,
    c_key: str = S.C_CALL,
    library_key: str = S.LIBRARY,
) -> pd.DataFrame:
    """Discover candidate donor germline SNPs using coverage-aware clone frequency in zero/low-SHM controls.

    For each V gene and germline position, counts how many *distinct rearrangements (clones)* carry a given
    substitution divided by the number of distinct clones whose alignment actually covers that germline position
    (preventing 5'-truncated 3'-captured reads from diluting the denominator, and preventing a single expanded clone
    from masquerading as a germline SNP).

    Internal control strata scanned:

    1. **TCR loci** (``TRA``, ``TRB``, ``TRG``, ``TRD``): zero biological SHM.
    2. **Unswitched IGH** (``IgM``, ``IgD``): naive-enriched heavy-chain baseline.
    3. **Light chains** (``IGK``, ``IGL``): scanned in ``naive_libraries`` (if provided) at ``min_freq``, otherwise
       across all clones at the stricter ``light_min_freq`` and ``light_min_covering_clones``.

    Parameters
    ----------
    air
        Receptor table with MiXCR ``v_alignment_mixcr`` or AIRR ``v_sequence_alignment`` / ``v_germline_alignment``.
    min_covering_clones
        Minimum number of independent clones covering a germline position to test it.
    min_freq
        Minimum fraction of covering clones sharing the identical ``(pos, ref, alt)`` substitution to flag as a SNP.
    min_v_aligned_nt, max_v_indels
        Quality floors for reads entering SNP discovery.
    control_loci, unswitched_isotypes
        Zero-SHM TCR loci and unswitched IGH isotype classes used as negative controls.
    include_light_controls, light_min_covering_clones, light_min_freq
        Controls for light-chain germline SNP discovery.
    naive_libraries
        Optional library labels known to be unimmunised / naive (e.g. ``("Mock", "D3")``); when given, light chains
        from those libraries are scanned at ``min_covering_clones`` and ``min_freq``.
    mixcr_v_alignment, sequence_alignment, germline_alignment
        Alignment columns.
    v_key, j_key, locus_key, junction_key, c_key, library_key
        Column names.

    Returns
    -------
    pandas.DataFrame
        Columns ``source``, ``v_gene``, ``pos``, ``ref``, ``alt``, ``clones_with_alt``, ``clones_covering``, ``freq``.
    """
    cols_out = ["source", "v_gene", "pos", "ref", "alt", "clones_with_alt", "clones_covering", "freq"]
    if len(air) == 0 or v_key not in air.columns:
        return pd.DataFrame(columns=cols_out)
    use_mixcr = mixcr_v_alignment in air.columns
    seq_col, germ_col = sequence_alignment, germline_alignment
    if not use_mixcr and not ({seq_col, germ_col} <= set(air.columns)):
        if {"sequence_alignment", "germline_alignment"} <= set(air.columns):
            seq_col, germ_col = "sequence_alignment", "germline_alignment"
        else:
            return pd.DataFrame(columns=cols_out)

    vg = gene_name(air[v_key]).fillna("").astype(str).to_numpy()
    jg = (
        gene_name(air[j_key]).fillna("").astype(str).to_numpy()
        if j_key in air.columns
        else np.full(len(air), "", dtype=object)
    )
    loc = (
        air[locus_key].astype("string").fillna("").str.upper().to_numpy()
        if locus_key in air.columns
        else np.full(len(air), "", dtype=object)
    )
    jaa = (
        air[junction_key].astype("string").fillna("").str.upper().to_numpy()
        if junction_key in air.columns
        else np.arange(len(air)).astype(str)
    )
    iso = _isotype_class(air, c_key=c_key)

    n = len(air)
    v_t0 = np.zeros(n, dtype=np.int64)
    v_t1 = np.zeros(n, dtype=np.int64)
    v_al = np.zeros(n, dtype=np.int64)
    v_ind = np.zeros(n, dtype=np.int64)
    v_subs: list[tuple[tuple[int, str, str], ...]] = [() for _ in range(n)]

    if use_mixcr:
        for i, val in enumerate(air[mixcr_v_alignment].to_numpy(dtype=object)):
            r0, r1, _rl, al, _ns, nind, subs, _mi, _ = _parse_mixcr_first(val)
            v_t0[i], v_t1[i], v_al[i], v_ind[i], v_subs[i] = r0, r1, al, nind, subs
    else:
        gstarts = (
            pd.to_numeric(air["v_germline_start"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
            if "v_germline_start" in air.columns
            else np.ones(n, dtype=np.int64)
        )
        qvals = air[seq_col].to_numpy(dtype=object)
        gvals = air[germ_col].to_numpy(dtype=object)
        for i, (qv, gv) in enumerate(zip(qvals, gvals, strict=True)):
            al, nind, _mi, _og, _mg, subs, g_start, g_end = _airr_gap_and_indel_metrics(qv, gv)
            g0 = _airr_germline_offset(qv, gv, int(gstarts[i]))
            v_t0[i] = g0 + g_start
            v_t1[i] = g0 + g_end
            v_al[i] = al
            v_ind[i] = nind
            v_subs[i] = tuple((g0 + p, r, a) for p, r, a in subs)

    ok_base = (v_al >= min_v_aligned_nt) & (v_ind <= max_v_indels) & (vg != "")

    def _scan(mask: np.ndarray, src: str, mc: int, mf: float) -> list[dict[str, Any]]:
        idx = np.flatnonzero(ok_base & mask)
        if len(idx) < mc:
            return []
        # One representative (longest V alignment) per independent clonotype: within (v_gene, j_gene, len(junction_aa)),
        # merge junction_aa sequences at >= 0.80 AA identity so CDR3 SHM variants of one expanded clone count as 1 clone.
        order = idx[np.argsort(-v_al[idx], kind="stable")]
        by_v: dict[str, list[int]] = defaultdict(list)
        seen_cdr3: dict[tuple[str, str, str, int], list[str]] = defaultdict(list)
        for p in order:
            vn = str(vg[p])
            jn = str(jg[p])
            ln = str(loc[p])
            ja = str(jaa[p])
            bucket = (ln, vn, jn, len(ja))
            reps = seen_cdr3[bucket]
            if ja and any(sum(a == b for a, b in zip(ja, r, strict=True)) / len(ja) >= 0.80 for r in reps):
                continue
            if ja:
                reps.append(ja)
            by_v[vn].append(int(p))
        found: list[dict[str, Any]] = []
        for v_name, plist in by_v.items():
            if len(plist) < mc:
                continue
            lo = min(int(v_t0[p]) for p in plist)
            hi = max(int(v_t1[p]) for p in plist)
            if hi <= lo:
                continue
            cov = np.zeros(hi - lo + 1, dtype=np.int32)
            sc: Counter[tuple[int, str, str]] = Counter()
            for p in plist:
                a0, a1 = int(v_t0[p]), int(v_t1[p])
                if a1 > a0:
                    cov[a0 - lo : a1 - lo] += 1
                for item in v_subs[p]:
                    sc[item] += 1
            for (pos, ref, alt), cnt in sc.items():
                if lo <= pos < hi:
                    n_cov = int(cov[pos - lo])
                    if n_cov >= mc and (cnt / n_cov) >= mf:
                        found.append(
                            {
                                "source": src,
                                "v_gene": v_name,
                                "pos": int(pos),
                                "ref": ref,
                                "alt": alt,
                                "clones_with_alt": int(cnt),
                                "clones_covering": n_cov,
                                "freq": float(cnt / n_cov),
                            }
                        )
        return found

    rows: list[dict[str, Any]] = []
    ctrl_set = {c.upper() for c in control_loci}
    unsw_set = set(unswitched_isotypes)
    rows.extend(_scan(np.isin(loc, list(ctrl_set)), "TCR", min_covering_clones, min_freq))
    rows.extend(_scan((loc == "IGH") & np.isin(iso, list(unsw_set)), "IGH_unswitched", min_covering_clones, min_freq))
    if include_light_controls:
        light_m = np.isin(loc, ["IGK", "IGL"])
        if naive_libraries is not None and library_key in air.columns:
            lib_m = air[library_key].astype("string").isin(list(naive_libraries)).fillna(False).to_numpy()
            if (ok_base & light_m & lib_m).sum() >= min_covering_clones:
                rows.extend(_scan(light_m & lib_m, "IGKL_naive", min_covering_clones, min_freq))
            else:
                rows.extend(_scan(light_m, "IGKL_strict", light_min_covering_clones, light_min_freq))
        else:
            rows.extend(_scan(light_m, "IGKL_strict", light_min_covering_clones, light_min_freq))

    if not rows:
        return pd.DataFrame(columns=cols_out)
    df = pd.DataFrame(rows, columns=cols_out)
    df = df.sort_values(["v_gene", "pos", "alt", "freq"], ascending=[True, True, True, False])
    return df.drop_duplicates(["v_gene", "pos", "alt"]).reset_index(drop=True)


def _snp_lookup(snps: pd.DataFrame | Iterable[tuple[str, int, str]] | None) -> set[tuple[str, int, str]]:
    if snps is None:
        return set()
    if isinstance(snps, pd.DataFrame):
        if len(snps) == 0:
            return set()
        need = {"v_gene", "pos", "alt"}
        if not need <= set(snps.columns):
            raise KeyError(f"germline_snps DataFrame must contain columns {sorted(need)}")
        return {
            (str(v), int(p), str(a).upper()) for v, p, a in zip(snps["v_gene"], snps["pos"], snps["alt"], strict=True)
        }
    return {(str(v), int(p), str(a).upper()) for v, p, a in snps}


def mask_germline_snps(
    air: pd.DataFrame,
    snps: pd.DataFrame | Iterable[tuple[str, int, str]],
    *,
    mixcr_v_alignment: str = "v_alignment_mixcr",
    sequence_alignment: str = "v_sequence_alignment",
    germline_alignment: str = "v_germline_alignment",
    v_key: str = S.V_CALL,
    in_place_column: bool = True,
    key_added: str | None = None,
) -> pd.DataFrame:
    """Mask discovered or supplied germline SNPs from MiXCR or AIRR V alignments.

    For MiXCR alignments, removes matching ``S<ref><pos><alt>`` substitution tokens from the first hit so downstream
    :func:`spaclone.bcr.shm` and lineage tree builders automatically exclude strain germline polymorphisms. For AIRR
    alignments, replaces the donor germline base in ``germline_alignment`` with the inferred allele base ``alt``.

    Parameters
    ----------
    air
        Receptor table.
    snps
        Output of :func:`discover_germline_snps` or iterable of ``(v_gene, pos, alt)`` tuples.
    mixcr_v_alignment, sequence_alignment, germline_alignment, v_key
        Column names.
    in_place_column
        When ``True`` (default) and ``key_added is None``, updates the alignment column in the returned copy;
        otherwise writes the masked alignment to ``key_added`` (e.g. ``"v_alignment_mixcr_masked"``).
    key_added
        Optional destination column name for the masked alignment.

    Returns
    -------
    pandas.DataFrame
        A copy of ``air`` with germline SNPs masked and ``lr_snps_masked`` (count of masked SNPs per record) added.
    """
    out = air.copy()
    lookup = _snp_lookup(snps)
    n = len(out)
    masked_n = np.zeros(n, dtype=np.int64)
    if not lookup or n == 0 or v_key not in out.columns:
        out["lr_snps_masked"] = masked_n
        return out

    vg = gene_name(out[v_key]).fillna("").astype(str).to_numpy()
    if mixcr_v_alignment and mixcr_v_alignment in out.columns:
        dest = (
            key_added
            if key_added is not None
            else (mixcr_v_alignment if in_place_column else f"{mixcr_v_alignment}_masked")
        )
        raw_vals = out[mixcr_v_alignment].to_numpy(dtype=object)
        new_vals = np.empty(n, dtype=object)
        for i, (v_name, val) in enumerate(zip(vg, raw_vals, strict=True)):
            if not isinstance(val, str) or not val:
                new_vals[i] = val
                continue
            _, _, _, _, _, _, subs, _, first_hit = _parse_mixcr_first(val)
            if not subs:
                new_vals[i] = val
                continue
            kept = [s for s in subs if (v_name, s[0], s[2]) not in lookup]
            n_rem = len(subs) - len(kept)
            if n_rem == 0:
                new_vals[i] = val
                continue
            masked_n[i] = n_rem
            rest = val.split(";", 1)[1] if ";" in val else ""
            rewritten = _format_mixcr_subs_only(first_hit, kept, keep_indels=True)
            new_vals[i] = f"{rewritten};{rest}" if rest else rewritten
        out[dest] = new_vals
    elif {sequence_alignment, germline_alignment} <= set(out.columns) or {
        "sequence_alignment",
        "germline_alignment",
    } <= set(out.columns):
        seq_col, germ_col = (
            (sequence_alignment, germline_alignment)
            if {sequence_alignment, germline_alignment} <= set(out.columns)
            else ("sequence_alignment", "germline_alignment")
        )
        dest = key_added if key_added is not None else (germ_col if in_place_column else f"{germ_col}_masked")
        gstarts = (
            pd.to_numeric(out["v_germline_start"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
            if "v_germline_start" in out.columns
            else np.ones(n, dtype=np.int64)
        )
        qvals = out[seq_col].to_numpy(dtype=object)
        gvals = out[germ_col].to_numpy(dtype=object)
        new_g = np.empty(n, dtype=object)
        for i, (v_name, qv, gv, gs) in enumerate(zip(vg, qvals, gvals, gstarts, strict=True)):
            if not isinstance(qv, str) or not isinstance(gv, str) or not gv:
                new_g[i] = gv
                continue
            gl = list(gv)
            qu = qv.upper()
            pos_g = _airr_germline_offset(qv, gv, int(gs))
            cnt = 0
            for k in range(min(len(gl), len(qu))):
                gc = gl[k].upper()
                if gc not in "-.":
                    qc = qu[k]
                    if qc != gc and (v_name, pos_g, qc) in lookup:
                        gl[k] = qc
                        cnt += 1
                    pos_g += 1
            masked_n[i] = cnt
            new_g[i] = "".join(gl)
        out[dest] = new_g
    out["lr_snps_masked"] = masked_n
    return out


# --------------------------------------------------------------------------------------------- 3. Consensus


def _cluster_indices(
    pos_list: list[int],
    seqs: np.ndarray,
    vgs: np.ndarray,
    jgs: np.ndarray,
    cdr3s: np.ndarray,
    identity: float,
) -> list[list[int]]:
    """Greedy longest-first centroid clustering within a UMI or spatial spot (vsearch-like)."""
    if len(pos_list) <= 1:
        return [pos_list]
    order = sorted(pos_list, key=lambda p: (-len(seqs[p]), p))
    clusters: list[list[int]] = []
    centroids: list[int] = []
    for p in order:
        sp = seqs[p]
        vp = vgs[p]
        jp = jgs[p]
        cp = cdr3s[p]
        placed = False
        for ci, c_p in enumerate(centroids):
            vc = vgs[c_p]
            # Fast V-family and J-gene compatibility gate
            if vp and vc and vp != vc and vp.split("-", 1)[0] != vc.split("-", 1)[0]:
                continue
            if jp and jgs[c_p] and jp != jgs[c_p]:
                continue
            if identity >= 1.0:
                if sp == seqs[c_p] and cp == cdr3s[c_p]:
                    clusters[ci].append(p)
                    placed = True
                    break
            else:
                if sp and seqs[c_p]:
                    ok_seq = _overlap_identity(sp, seqs[c_p], min_id=identity) >= identity
                else:
                    ok_seq = True
                if ok_seq:
                    cc = cdr3s[c_p]
                    if cp == cc or (
                        abs(len(cp) - len(cc)) <= 1
                        and len(cp) > 0
                        and len(cc) > 0
                        and _overlap_identity(cp, cc, min_id=0.85) >= 0.85
                    ):
                        clusters[ci].append(p)
                        placed = True
                        break
        if not placed:
            centroids.append(p)
            clusters.append([p])
    return clusters


def _pick_representative(
    cl: list[int],
    *,
    quality_rank: bool,
    v_indels: np.ndarray,
    full_prod: np.ndarray,
    subreads: np.ndarray,
    polished: np.ndarray,
    v_aligned: np.ndarray,
    rqual: np.ndarray,
    weights: np.ndarray,
) -> int:
    if not quality_rank:
        return max(cl, key=lambda p: (weights[p], v_aligned[p], -p))
    return max(
        cl,
        key=lambda p: (
            1 if v_indels[p] == 0 else 0,
            1 if full_prod[p] else 0,
            1 if (np.isfinite(subreads[p]) and subreads[p] >= 1) else 0,
            1 if polished[p] else 0,
            weights[p],
            v_aligned[p],
            rqual[p] if np.isfinite(rqual[p]) else -1.0,
            -p,
        ),
    )


def _collapse_stage(
    df: pd.DataFrame,
    group_keys: np.ndarray,
    *,
    identity: float,
    consensus_freq: float,
    min_consensus_count: int,
    require_productive: bool,
    quality_rank: bool,
    weight_by_productive: bool,
    mixcr_v_alignment: str,
    sequence_alignment: str,
    germline_alignment: str,
    full_alignment: str,
    sequence_key: str | None,
    reads_key: str,
    v_key: str,
    j_key: str,
    junction_nt_key: str,
    admit_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Vectorized singleton fast-path + exact sequence/alignment consensus for multi-record clusters."""
    df = df.reset_index(drop=True)
    n = len(df)
    if n == 0:
        return df.copy()

    use_mixcr = bool(mixcr_v_alignment) and mixcr_v_alignment in df.columns
    use_airr_v = (not use_mixcr) and ({sequence_alignment, germline_alignment} <= set(df.columns))
    use_airr_full = (not use_mixcr) and ({full_alignment, "germline_alignment"} <= set(df.columns))
    reads_in = (
        pd.to_numeric(df[reads_key], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        if reads_key in df.columns
        else np.ones(n, dtype=float)
    )
    n_prod_in = (
        pd.to_numeric(df["n_productive_reads"], errors="coerce")
        .fillna(pd.Series(reads_in, index=df.index))
        .to_numpy(dtype=float)
        if "n_productive_reads" in df.columns
        else None
    )
    full_prod = (
        df["lr_full_productive"].to_numpy(dtype=bool) if "lr_full_productive" in df.columns else np.ones(n, dtype=bool)
    )
    admit = np.asarray(admit_mask, dtype=bool) if admit_mask is not None else full_prod
    v_indels = (
        df["lr_v_indels"].to_numpy(dtype=np.int64) if "lr_v_indels" in df.columns else np.zeros(n, dtype=np.int64)
    )
    v_aligned = (
        df["lr_v_aligned_nt"].to_numpy(dtype=np.int64)
        if "lr_v_aligned_nt" in df.columns
        else np.zeros(n, dtype=np.int64)
    )
    subreads = df["lr_subread_count"].to_numpy(dtype=float) if "lr_subread_count" in df.columns else np.full(n, np.nan)
    rqual = df["lr_read_qual"].to_numpy(dtype=float) if "lr_read_qual" in df.columns else np.full(n, np.nan)
    polished = df["lr_is_polished"].to_numpy(dtype=bool) if "lr_is_polished" in df.columns else np.zeros(n, dtype=bool)

    counts = pd.Series(group_keys).map(pd.Series(group_keys).value_counts()).to_numpy(dtype=np.int64)
    sing_mask = (counts == 1) & (reads_in >= min_consensus_count)
    if require_productive:
        sing_mask &= admit
    sing_df = df.loc[sing_mask].copy()
    if reads_key not in sing_df.columns:
        sing_df[reads_key] = reads_in[sing_mask]
    if "n_productive_reads" not in sing_df.columns:
        sing_df["n_productive_reads"] = np.where(full_prod[sing_mask], reads_in[sing_mask], 0.0)
    sing_df["n_cluster_members"] = 1

    multi_idx = np.flatnonzero(counts >= 2)
    if len(multi_idx) == 0:
        return sing_df.reset_index(drop=True)

    vgs = (
        gene_name(df[v_key]).fillna("").astype(str).to_numpy() if v_key in df.columns else np.full(n, "", dtype=object)
    )
    v_raw = (
        df[v_key].astype("string").fillna("").str.strip().to_numpy()
        if v_key in df.columns
        else np.full(n, "", dtype=object)
    )
    jgs = (
        gene_name(df[j_key]).fillna("").astype(str).to_numpy() if j_key in df.columns else np.full(n, "", dtype=object)
    )
    cdr3s = (
        df[junction_nt_key].astype("string").fillna("").str.upper().to_numpy()
        if junction_nt_key in df.columns
        else np.full(n, "", dtype=object)
    )
    if sequence_key is not None and sequence_key in df.columns:
        seqs = df[sequence_key].astype("string").fillna("").str.upper().to_numpy()
    elif "sequence" in df.columns:
        seqs = df["sequence"].astype("string").fillna("").str.upper().to_numpy()
    else:
        seqs = cdr3s

    v_aln_raw = df[mixcr_v_alignment].to_numpy(dtype=object) if use_mixcr else None
    airr_qv = df[sequence_alignment].to_numpy(dtype=object) if use_airr_v else None
    airr_gv = df[germline_alignment].to_numpy(dtype=object) if use_airr_v else None
    airr_fv = df[full_alignment].to_numpy(dtype=object) if use_airr_full else None
    airr_fgv = df["germline_alignment"].to_numpy(dtype=object) if use_airr_full else None
    gstarts = (
        pd.to_numeric(df["v_germline_start"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
        if "v_germline_start" in df.columns
        else np.ones(n, dtype=np.int64)
    )
    parsed_cache: dict[int, tuple] = {}

    def _get_parsed(p: int) -> tuple:
        if p not in parsed_cache:
            parsed_cache[p] = _parse_mixcr_first(v_aln_raw[p])  # type: ignore[index]
        return parsed_cache[p]

    groups: dict[Any, list[int]] = defaultdict(list)
    for p in multi_idx:
        groups[group_keys[p]].append(int(p))

    rep_rows: list[int] = []
    new_reads: list[float] = []
    new_nprod: list[float] = []
    new_nmem: list[int] = []
    new_valn: list[Any] = []
    new_airr_v: list[Any] = []
    new_airr_full: list[Any] = []
    new_seq: list[str] = []
    new_subreads: list[float] = []
    new_polished: list[bool] = []

    def _select_voters(cl_p: list[int], rep_p: int) -> tuple[list[int], list[int]]:
        vg_rep = vgs[rep_p]
        same_v = [p for p in cl_p if vgs[p] == vg_rep]
        exact_v = [p for p in same_v if v_raw[p] == v_raw[rep_p]]
        if exact_v:
            same_v = exact_v
        # Exclude 0-subread unpolished reads from voting whenever subread-supported voters exist
        sub_v = [p for p in same_v if (not np.isfinite(subreads[p])) or (subreads[p] >= 1)]
        if sub_v:
            same_v = sub_v
        clean_v = [p for p in same_v if v_indels[p] == 0]
        return (clean_v if clean_v else same_v), clean_v

    def _accumulate_airr_votes(
        voters: list[int],
        vw: list[float],
        q_arr: np.ndarray,
        g_arr: np.ndarray,
    ) -> tuple[dict[int, dict[str, float]], dict[int, float]]:
        votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        cov: dict[int, float] = defaultdict(float)
        for p, w in zip(voters, vw, strict=True):
            qv, gv = q_arr[p], g_arr[p]
            if not isinstance(qv, str) or not isinstance(gv, str) or not qv or not gv:
                continue
            pos_g = _airr_germline_offset(qv, gv, int(gstarts[p]))
            for k in range(min(len(qv), len(gv))):
                gc = gv[k].upper()
                if gc not in "-.":
                    qc = qv[k].upper()
                    if qc in _ACGT:
                        votes[pos_g][qc] += w
                        cov[pos_g] += w
                    pos_g += 1
        return votes, cov

    for plist in groups.values():
        for cl in _cluster_indices(plist, seqs, vgs, jgs, cdr3s, identity=identity):
            cc_total = float(sum(reads_in[p] for p in cl))
            if cc_total < min_consensus_count:
                continue
            cl_p = [p for p in cl if admit[p]] if require_productive else cl
            if not cl_p:
                continue
            n_prod_sum = float(
                sum(
                    float(n_prod_in[p])
                    if (n_prod_in is not None and weight_by_productive)
                    else (float(reads_in[p]) if full_prod[p] else 0.0)
                    for p in cl_p
                )
            )
            rep_p = _pick_representative(
                cl_p,
                quality_rank=quality_rank,
                v_indels=v_indels,
                full_prod=full_prod,
                subreads=subreads,
                polished=polished,
                v_aligned=v_aligned,
                rqual=rqual,
                weights=reads_in if not weight_by_productive or n_prod_in is None else n_prod_in,
            )

            voters, clean_v = _select_voters(cl_p, rep_p)
            vw = [
                float(n_prod_in[p]) if (n_prod_in is not None and weight_by_productive) else float(reads_in[p])
                for p in voters
            ]

            # Update MiXCR V alignment by weighted majority vote across clean same-V reads
            if use_mixcr:
                if len(voters) == 1:
                    new_valn.append(v_aln_raw[voters[0]])  # type: ignore[index]
                else:
                    pv_list = [_get_parsed(p) for p in voters]
                    lo = min(x[0] for x in pv_list)
                    hi = max(x[1] for x in pv_list)
                    if hi > lo:
                        cov_arr = np.zeros(hi - lo + 1, dtype=float)
                        sv: dict[int, dict[tuple[str, str], float]] = defaultdict(lambda: defaultdict(float))
                        for x, w in zip(pv_list, vw, strict=True):
                            if x[1] > x[0]:
                                cov_arr[x[0] - lo : x[1] - lo] += w
                            for pos, ref, alt in x[6]:
                                sv[pos][(ref, alt)] += w
                        cons_subs: list[tuple[int, str, str]] = []
                        for pos, cnts in sorted(sv.items()):
                            if lo <= pos < hi and cov_arr[pos - lo] > 0:
                                (ref, alt), w_alt = max(cnts.items(), key=lambda kv: (kv[1], kv[0]))
                                if (w_alt / cov_arr[pos - lo]) >= consensus_freq:
                                    cons_subs.append((pos, ref, alt))
                        # Anchor on the voter with longest V coverage
                        best_v_idx = max(range(len(voters)), key=lambda k: (pv_list[k][3], vw[k]))
                        raw_best = str(v_aln_raw[voters[best_v_idx]])  # type: ignore[index]
                        first_hit = pv_list[best_v_idx][8]
                        rest = raw_best.split(";", 1)[1] if ";" in raw_best else ""
                        b_r0, b_r1 = pv_list[best_v_idx][0], pv_list[best_v_idx][1]
                        cons_in_span = [s for s in cons_subs if b_r0 <= s[0] < b_r1]
                        rewritten = _format_mixcr_subs_only(first_hit, cons_in_span, keep_indels=not bool(clean_v))
                        new_valn.append(f"{rewritten};{rest}" if rest else rewritten)
                    else:
                        new_valn.append(v_aln_raw[rep_p])  # type: ignore[index]

            # Update AIRR alignments in germline coordinate register
            if use_airr_v and airr_qv is not None and airr_gv is not None:
                if len(voters) == 1:
                    new_airr_v.append(airr_qv[voters[0]])
                else:
                    votes_v, cov_v = _accumulate_airr_votes(voters, vw, airr_qv, airr_gv)
                    g0_rep = _airr_germline_offset(airr_qv[rep_p], airr_gv[rep_p], int(gstarts[rep_p]))
                    new_airr_v.append(
                        _polish_airr_pair_with_votes(
                            airr_qv[rep_p],
                            airr_gv[rep_p],
                            g0_rep,
                            votes_v,
                            cov_v,
                            consensus_freq=consensus_freq,
                        )
                    )
            if use_airr_full and airr_fv is not None and airr_fgv is not None:
                if len(voters) == 1:
                    new_airr_full.append(airr_fv[voters[0]])
                else:
                    votes_f, cov_f = _accumulate_airr_votes(voters, vw, airr_fv, airr_fgv)
                    g0_rep_f = _airr_germline_offset(airr_fv[rep_p], airr_fgv[rep_p], int(gstarts[rep_p]))
                    new_airr_full.append(
                        _polish_airr_pair_with_votes(
                            airr_fv[rep_p],
                            airr_fgv[rep_p],
                            g0_rep_f,
                            votes_f,
                            cov_f,
                            consensus_freq=consensus_freq,
                        )
                    )

            if sequence_key is not None and sequence_key in df.columns:
                new_seq.append(
                    _consensus_nucleotide_sequence(
                        [seqs[p] for p in voters],
                        vw,
                        freq=consensus_freq,
                        anchor=seqs[rep_p],
                    )
                )

            sr_vals = [subreads[p] for p in voters if np.isfinite(subreads[p])]
            rep_rows.append(rep_p)
            new_reads.append(cc_total)
            new_nprod.append(n_prod_sum)
            new_nmem.append(len(cl))
            new_subreads.append(float(max(sr_vals)) if sr_vals else np.nan)
            new_polished.append(any(polished[p] for p in voters))

    if not rep_rows:
        return sing_df.reset_index(drop=True)

    multi_df = df.iloc[rep_rows].copy().reset_index(drop=True)
    multi_df[reads_key] = np.asarray(new_reads, dtype=float)
    multi_df["n_productive_reads"] = np.asarray(new_nprod, dtype=float)
    multi_df["n_cluster_members"] = np.asarray(new_nmem, dtype=np.int64)
    if "lr_subread_count" in multi_df.columns:
        multi_df["lr_subread_count"] = np.asarray(new_subreads, dtype=float)
    if "lr_is_polished" in multi_df.columns:
        multi_df["lr_is_polished"] = np.asarray(new_polished, dtype=bool)
    if use_mixcr:
        multi_df[mixcr_v_alignment] = new_valn
    if use_airr_v:
        multi_df[sequence_alignment] = new_airr_v
    if use_airr_full:
        multi_df[full_alignment] = new_airr_full
    if sequence_key is not None and sequence_key in multi_df.columns:
        multi_df[sequence_key] = new_seq
    return pd.concat([sing_df, multi_df], ignore_index=True)


def _polish_same_clone_spot(
    df: pd.DataFrame,
    *,
    consensus_freq: float,
    mixcr_v_alignment: str,
    sequence_alignment: str,
    germline_alignment: str,
    full_alignment: str,
    spot_key: str,
    locus_key: str,
    v_key: str,
    j_key: str,
    junction_key: str,
    library_key: str,
) -> pd.DataFrame:
    """Non-destructive same-clone spot polishing: vote V substitutions across >=2 clean UMIs on the same spot."""
    if len(df) == 0:
        return df
    use_mixcr = bool(mixcr_v_alignment) and mixcr_v_alignment in df.columns
    use_airr_v = (not use_mixcr) and ({sequence_alignment, germline_alignment} <= set(df.columns))
    use_airr_full = (not use_mixcr) and ({full_alignment, "germline_alignment"} <= set(df.columns))
    if not (use_mixcr or use_airr_v or use_airr_full):
        return df

    out = df.copy().reset_index(drop=True)
    n = len(out)
    lib = out[library_key].astype(str).to_numpy() if library_key in out.columns else np.full(n, "", dtype=object)
    sp = out[spot_key].astype(str).to_numpy()
    loc = out[locus_key].astype(str).to_numpy() if locus_key in out.columns else np.full(n, "", dtype=object)
    vg = (
        gene_name(out[v_key]).fillna("").astype(str).to_numpy()
        if v_key in out.columns
        else np.full(n, "", dtype=object)
    )
    jg = (
        gene_name(out[j_key]).fillna("").astype(str).to_numpy()
        if j_key in out.columns
        else np.full(n, "", dtype=object)
    )
    jaa = (
        out[junction_key].astype("string").fillna("").to_numpy()
        if junction_key in out.columns
        else np.full(n, "", dtype=object)
    )
    keys = np.array(
        [f"{a}|{b}|{c}|{d}|{e}|{f}" for a, b, c, d, e, f in zip(lib, sp, loc, vg, jg, jaa, strict=True)], dtype=object
    )

    vc = pd.Series(keys).value_counts()
    multi = pd.Series(keys).map(vc).to_numpy(dtype=np.int64) >= 2
    if not multi.any():
        return out

    v_ind = out["lr_v_indels"].to_numpy(dtype=np.int64) if "lr_v_indels" in out.columns else np.zeros(n, dtype=np.int64)
    subreads = (
        out["lr_subread_count"].to_numpy(dtype=float) if "lr_subread_count" in out.columns else np.full(n, np.nan)
    )
    groups: dict[Any, list[int]] = defaultdict(list)
    for p in np.flatnonzero(multi):
        groups[keys[p]].append(int(p))

    def _pick_spot_voters(plist: list[int]) -> list[int]:
        clean = [p for p in plist if v_ind[p] == 0]
        sub_clean = [p for p in clean if (not np.isfinite(subreads[p])) or (subreads[p] >= 1)]
        return sub_clean if len(sub_clean) >= 2 else clean

    if use_mixcr:
        v_aln = out[mixcr_v_alignment].to_numpy(dtype=object)
        new_aln = v_aln.copy()
        for plist in groups.values():
            voters = _pick_spot_voters(plist)
            if len(voters) < 2:
                continue
            pvs = [_parse_mixcr_first(v_aln[p]) for p in voters]
            lo = min(x[0] for x in pvs)
            hi = max(x[1] for x in pvs)
            if hi <= lo:
                continue
            cov = np.zeros(hi - lo + 1, dtype=np.int32)
            sv: dict[int, Counter[tuple[str, str]]] = defaultdict(Counter)
            for x in pvs:
                if x[1] > x[0]:
                    cov[x[0] - lo : x[1] - lo] += 1
                for pos, ref, alt in x[6]:
                    sv[pos][(ref, alt)] += 1
            for p, x in zip(voters, pvs, strict=True):
                if not x[6]:
                    continue
                kept = [
                    (pos, ref, alt)
                    for pos, ref, alt in x[6]
                    if not (lo <= pos < hi and cov[pos - lo] >= 2)
                    or (sv[pos][(ref, alt)] / cov[pos - lo]) >= consensus_freq
                ]
                if len(kept) < len(x[6]):
                    raw = str(v_aln[p])
                    rest = raw.split(";", 1)[1] if ";" in raw else ""
                    rewritten = _format_mixcr_subs_only(x[8], kept, keep_indels=True)
                    new_aln[p] = f"{rewritten};{rest}" if rest else rewritten
        out[mixcr_v_alignment] = new_aln
        return out

    gstarts = (
        pd.to_numeric(out["v_germline_start"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
        if "v_germline_start" in out.columns
        else np.ones(n, dtype=np.int64)
    )

    def _polish_airr_col(q_col: str, g_col: str) -> None:
        q_arr = out[q_col].to_numpy(dtype=object)
        g_arr = out[g_col].to_numpy(dtype=object)
        new_q = q_arr.copy()
        for plist in groups.values():
            voters = _pick_spot_voters(plist)
            if len(voters) < 2:
                continue
            votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            cov_m: dict[int, float] = defaultdict(float)
            offsets: dict[int, int] = {}
            for p in voters:
                qv, gv = q_arr[p], g_arr[p]
                if not isinstance(qv, str) or not isinstance(gv, str) or not qv or not gv:
                    continue
                g0 = _airr_germline_offset(qv, gv, int(gstarts[p]))
                offsets[p] = g0
                pos_g = g0
                for k in range(min(len(qv), len(gv))):
                    gc = gv[k].upper()
                    if gc not in "-.":
                        qc = qv[k].upper()
                        if qc in _ACGT:
                            votes[pos_g][qc] += 1.0
                            cov_m[pos_g] += 1.0
                        pos_g += 1
            for p in voters:
                if p not in offsets:
                    continue
                new_q[p] = _polish_airr_pair_with_votes(
                    q_arr[p],
                    g_arr[p],
                    offsets[p],
                    votes,
                    cov_m,
                    consensus_freq=consensus_freq,
                    min_cov=2.0,
                )
        out[q_col] = new_q

    if use_airr_v:
        _polish_airr_col(sequence_alignment, germline_alignment)
    if use_airr_full:
        _polish_airr_col(full_alignment, "germline_alignment")
    return out


def consensus_long_reads(
    air: pd.DataFrame,
    *,
    level: Literal["umi", "spot", "two_stage"] = "umi",
    umi_identity: float = 0.95,
    spot_identity: float = 0.95,
    consensus_freq: float = 0.51,
    min_consensus_count: int = 1,
    require_productive: bool = True,
    quality_rank: bool = True,
    weight_by_productive: bool = True,
    polish_same_clone_spot: bool = True,
    top_per_spot: bool = False,
    rescue_tcr_v_indels: bool = False,
    chimera_mut_thresh: int = 6,
    chimera_window: int = 10,
    mixcr_v_alignment: str = "v_alignment_mixcr",
    sequence_alignment: str = "v_sequence_alignment",
    germline_alignment: str = "v_germline_alignment",
    full_alignment: str = "sequence_alignment",
    sequence_key: str = "vdj_sequence",
    spot_key: str = S.SPOT,
    umi_key: str = S.UMI,
    locus_key: str = S.LOCUS,
    v_key: str = S.V_CALL,
    j_key: str = S.J_CALL,
    junction_key: str = S.JUNCTION_AA,
    junction_nt_key: str = S.JUNCTION,
    reads_key: str = S.READS,
    library_key: str = S.LIBRARY,
) -> pd.DataFrame:
    """Cluster and build consensus sequences/alignments for long-read spatial BCR/TCR data.

    Implements both molecule-level UMI-collision-aware consensus (``level="umi"``) and SIRUP's two-stage UMI +
    within-spot consensus (``level="two_stage"``) or spot-only consensus (``level="spot"``) in pure Python:

    * **Stage 1 (UMI)**: within ``(library, spot_id, umi, locus)``, clusters reads at ``umi_identity`` (default 0.95)
      so short-UMI collisions across different clones stay separate while sequencing-error reads of the same molecule
      merge. Total read support ``consensus_count`` is counted *before* subsetting to productive reads (matching
      SIRUP's ``cc_bc_umi``), and ``n_productive_reads`` tracks productive support.
    * **Stage 2 (Spot, ``"spot"`` or ``"two_stage"``)**: clusters records within ``(library, spot_id, locus)`` at
      ``spot_identity`` weighted by ``n_productive_reads`` (SIRUP ``umi_weight=TRUE``), enforcing
      ``min_consensus_count``. With ``top_per_spot=True``, retains the top-count consensus per ``(spot_id, locus)``
      (matching ``SIRUP::collapseTopConsensusPerSpatialId``) and records ``prop_total_consensus``.
    * **Hybrid same-clone spot polishing (``polish_same_clone_spot=True`` in ``level="umi"``)**: without dropping any
      single-UMI spot, votes V-region substitutions by majority (``>= consensus_freq``) across >= 2 clean UMIs of the
      same clone on the same spot.

    Parameters
    ----------
    air
        Read-level or molecule-level receptor table (run :func:`long_read_qc` first, or it is called automatically).
    level
        ``"umi"`` (recommended for intramolecular consensus reads such as R2C2/HiFi), ``"two_stage"`` (SIRUP UMI +
        spot consensus for unpolished 1D ONT reads), or ``"spot"`` (when no UMI column is present).
    umi_identity, spot_identity
        Minimum 3'-anchored overlap sequence identity in ``(0, 1]`` for UMI and spot clustering. Use ``1.0`` for
        multi-cell 55 µm Visium BCR spots and ``0.95`` for near-single-cell 10 µm beads / Visium HD.
    consensus_freq
        Minimum fraction of covering reads required to retain a variant base/substitution (default ``0.51``).
    min_consensus_count
        Minimum total read support required per output consensus record (``1`` for R2C2/HiFi, ``2`` for unpolished ONT).
    require_productive
        Build consensus from full-V(D)J productive reads (``lr_full_productive``) and drop clusters with none.
    quality_rank
        Prefer indel-free, full-productive, subread-supported, longest-V reads as cluster representatives.
    weight_by_productive
        Weight Stage-2 spot voting by each molecule's ``n_productive_reads`` (SIRUP ``umi_weight=TRUE``).
    polish_same_clone_spot
        In ``level="umi"``, perform non-destructive majority-vote V substitution polishing across >= 2 clean UMIs of
        the same clone on the same spot.
    top_per_spot
        Keep only the highest-``consensus_count`` record per ``(library, spot_id, locus)`` and add
        ``prop_total_consensus`` (SIRUP ``collapseTopConsensusPerSpatialId``).
    mixcr_v_alignment, sequence_key, spot_key, umi_key, locus_key, v_key, j_key, junction_key, junction_nt_key, reads_key, library_key
        Column names.

    Returns
    -------
    pandas.DataFrame
        Consensus receptor table with updated ``consensus_count``, ``n_productive_reads``, ``n_cluster_members`` and
        refreshed ``lr_*`` QC metrics.
    """
    if level not in ("umi", "spot", "two_stage"):
        raise ValueError(f"level must be 'umi', 'spot' or 'two_stage', got {level!r}")
    if not (0.0 < umi_identity <= 1.0 and 0.0 < spot_identity <= 1.0):
        raise ValueError("umi_identity and spot_identity must lie in (0, 1]")
    if not (0.0 < consensus_freq <= 1.0):
        raise ValueError("consensus_freq must lie in (0, 1]")
    if min_consensus_count < 1:
        raise ValueError("min_consensus_count must be >= 1")
    if spot_key not in air.columns:
        if spot_key == S.SPOT and "cell_id" in air.columns:
            spot_key = "cell_id"
        else:
            raise KeyError(
                f"consensus_long_reads: column {spot_key!r} not in the table "
                f"(pass spot_key='cell_id' or your spatial barcode column)"
            )

    df = (
        air.copy()
        if "lr_full_productive" in air.columns
        else long_read_qc(
            air,
            mixcr_v_alignment=mixcr_v_alignment,
            sequence_key=sequence_key,
            sequence_alignment=sequence_alignment,
            germline_alignment=germline_alignment,
            full_alignment=full_alignment,
            junction_key=junction_key,
            chimera_mut_thresh=chimera_mut_thresh,
            chimera_window=chimera_window,
        )
    )
    if len(df) == 0:
        return df

    admit_mask: np.ndarray | None = None
    if rescue_tcr_v_indels and locus_key in df.columns and junction_key in df.columns:
        is_tcr = df[locus_key].astype("string").str.upper().isin(S.TCR_LOCI).fillna(False).to_numpy()
        valid_cdr3 = np.asarray(is_valid_junction(df[junction_key]), dtype=bool)
        admit_mask = df["lr_full_productive"].to_numpy(dtype=bool) | (is_tcr & valid_cdr3)

    seq_col = sequence_key if sequence_key in df.columns else ("sequence" if "sequence" in df.columns else None)
    has_umi = umi_key in df.columns and df[umi_key].notna().any()
    eff_level = level
    if eff_level in ("umi", "two_stage") and not has_umi:
        logger.warning("consensus_long_reads: no UMI values in %r; falling back to level='spot'", umi_key)
        eff_level = "spot"

    def _make_keys(frame: pd.DataFrame, include_umi: bool) -> np.ndarray:
        n_f = len(frame)
        lib = (
            frame[library_key].astype(str).to_numpy()
            if library_key in frame.columns
            else np.full(n_f, "", dtype=object)
        )
        sp = frame[spot_key].astype(str).to_numpy()
        loc = frame[locus_key].astype(str).to_numpy() if locus_key in frame.columns else np.full(n_f, "", dtype=object)
        if include_umi:
            u = frame[umi_key].astype("string").fillna("__NOUMI__").to_numpy()
            return np.array([f"{a}|{b}|{c}|{d}" for a, b, c, d in zip(lib, sp, u, loc, strict=True)], dtype=object)
        return np.array([f"{a}|{b}|{c}" for a, b, c in zip(lib, sp, loc, strict=True)], dtype=object)

    if eff_level == "umi":
        out = _collapse_stage(
            df,
            _make_keys(df, include_umi=True),
            identity=umi_identity,
            consensus_freq=consensus_freq,
            min_consensus_count=min_consensus_count,
            require_productive=require_productive,
            quality_rank=quality_rank,
            weight_by_productive=False,
            mixcr_v_alignment=mixcr_v_alignment,
            sequence_alignment=sequence_alignment,
            germline_alignment=germline_alignment,
            full_alignment=full_alignment,
            sequence_key=seq_col,
            reads_key=reads_key,
            v_key=v_key,
            j_key=j_key,
            junction_nt_key=junction_nt_key,
            admit_mask=admit_mask,
        )
        if polish_same_clone_spot and len(out):
            out = _polish_same_clone_spot(
                out,
                consensus_freq=consensus_freq,
                mixcr_v_alignment=mixcr_v_alignment,
                sequence_alignment=sequence_alignment,
                germline_alignment=germline_alignment,
                full_alignment=full_alignment,
                spot_key=spot_key,
                locus_key=locus_key,
                v_key=v_key,
                j_key=j_key,
                junction_key=junction_key,
                library_key=library_key,
            )
    elif eff_level == "spot":
        out = _collapse_stage(
            df,
            _make_keys(df, include_umi=False),
            identity=spot_identity,
            consensus_freq=consensus_freq,
            min_consensus_count=min_consensus_count,
            require_productive=require_productive,
            quality_rank=quality_rank,
            weight_by_productive=weight_by_productive,
            mixcr_v_alignment=mixcr_v_alignment,
            sequence_alignment=sequence_alignment,
            germline_alignment=germline_alignment,
            full_alignment=full_alignment,
            sequence_key=seq_col,
            reads_key=reads_key,
            v_key=v_key,
            j_key=j_key,
            junction_nt_key=junction_nt_key,
            admit_mask=admit_mask,
        )
    else:  # two_stage (exact SIRUP umi_support=TRUE architecture)
        mol = _collapse_stage(
            df,
            _make_keys(df, include_umi=True),
            identity=umi_identity,
            consensus_freq=consensus_freq,
            min_consensus_count=1,
            require_productive=require_productive,
            quality_rank=quality_rank,
            weight_by_productive=False,
            mixcr_v_alignment=mixcr_v_alignment,
            sequence_alignment=sequence_alignment,
            germline_alignment=germline_alignment,
            full_alignment=full_alignment,
            sequence_key=seq_col,
            reads_key=reads_key,
            v_key=v_key,
            j_key=j_key,
            junction_nt_key=junction_nt_key,
            admit_mask=admit_mask,
        )
        out = _collapse_stage(
            mol,
            _make_keys(mol, include_umi=False),
            identity=spot_identity,
            consensus_freq=consensus_freq,
            min_consensus_count=min_consensus_count,
            require_productive=False,
            quality_rank=quality_rank,
            weight_by_productive=weight_by_productive,
            mixcr_v_alignment=mixcr_v_alignment,
            sequence_alignment=sequence_alignment,
            germline_alignment=germline_alignment,
            full_alignment=full_alignment,
            sequence_key=seq_col,
            reads_key=reads_key,
            v_key=v_key,
            j_key=j_key,
            junction_nt_key=junction_nt_key,
        )

    if top_per_spot and len(out):
        gcols = [c for c in (library_key, spot_key, locus_key) if c in out.columns]
        tot_cc = out.groupby(gcols, sort=False)[reads_key].transform("sum")
        out["prop_total_consensus"] = np.where(tot_cc > 0, out[reads_key] / tot_cc, np.nan)
        sort_cols = [*gcols, reads_key] + (["lr_v_aligned_nt"] if "lr_v_aligned_nt" in out.columns else [])
        asc = [True] * len(gcols) + [False] * (len(sort_cols) - len(gcols))
        out = out.sort_values(sort_cols, ascending=asc, kind="stable").drop_duplicates(gcols, keep="first")
        out = out.reset_index(drop=True)

    # Refresh QC columns after consensus alignment updates, preserving caller chimera thresholds
    if len(out):
        out = long_read_qc(
            out,
            mixcr_v_alignment=mixcr_v_alignment,
            sequence_key=sequence_key,
            sequence_alignment=sequence_alignment,
            germline_alignment=germline_alignment,
            full_alignment=full_alignment,
            junction_key=junction_key,
            chimera_mut_thresh=chimera_mut_thresh,
            chimera_window=chimera_window,
        )
    out.attrs["spaclone"] = {
        **dict(air.attrs.get("spaclone", {})),
        "consensus_long_reads": {
            "level": eff_level,
            "umi_identity": float(umi_identity),
            "spot_identity": float(spot_identity),
            "consensus_freq": float(consensus_freq),
            "min_consensus_count": int(min_consensus_count),
            "polish_same_clone_spot": bool(polish_same_clone_spot),
            "top_per_spot": bool(top_per_spot),
            "n_in": int(len(air)),
            "n_out": int(len(out)),
        },
    }
    return out


# --------------------------------------------------------------------------------------------- 4. Neighbor bleedover


def collapse_neighbor_bleedover(
    air: pd.DataFrame,
    *,
    radius_um: float | None = None,
    sequence_key: str | None = None,
    reads_key: str = S.READS,
    spot_key: str = S.SPOT,
    locus_key: str = S.LOCUS,
    x_key: str = S.X,
    y_key: str = S.Y,
    library_key: str = S.LIBRARY,
) -> pd.DataFrame:
    """Collapse spatially adjacent spots carrying an identical receptor sequence to one representative spot.

    Pure-Python spatial-graph equivalent of ``SIRUP::collapseIdenticalNeighbors``. Within each library and unique
    receptor sequence, builds a KD-tree adjacency graph of spots within ``radius_um``, finds connected components
    (candidate diffusion/bleedover patches), and keeps the spot with the highest ``reads_key`` (ties broken by
    proximity to the component centroid, then spot id).

    Parameters
    ----------
    air
        Receptor table with ``x_um``, ``y_um`` coordinates.
    radius_um
        Neighbour distance threshold in µm. When ``None`` (default), estimated automatically as 1.5x the median
        nearest-neighbour spacing between distinct observed spots (clamped to ``[1.0, 150.0]`` µm).
    sequence_key
        Column defining identical sequences (default: first present of ``"sequence"``, ``"vdj_sequence"``,
        ``"sequence_alignment"``, ``"junction"``).
    reads_key, spot_key, locus_key, x_key, y_key, library_key
        Column names.

    Returns
    -------
    pandas.DataFrame
        Collapsed receptor table with bleedover neighbours removed and ``n_collapsed_neighbors`` added.
    """
    S.validate_air(air, required=(spot_key, x_key, y_key), numeric=(x_key, y_key))
    if len(air) < 2:
        out = air.copy().reset_index(drop=True)
        out["n_collapsed_neighbors"] = np.ones(len(out), dtype=np.int64)
        return out

    seq_col = sequence_key or next(
        (c for c in ("sequence", "vdj_sequence", "sequence_alignment", S.JUNCTION) if c in air.columns), None
    )
    if seq_col is None or seq_col not in air.columns:
        raise KeyError("collapse_neighbor_bleedover: no sequence column found (pass sequence_key=)")

    out = air.copy().reset_index(drop=True)
    lib_col = (
        out[library_key].astype(str).to_numpy()
        if library_key in out.columns
        else np.full(len(out), "lib", dtype=object)
    )
    loc_col = (
        out[locus_key].astype(str).to_numpy() if locus_key in out.columns else np.full(len(out), "all", dtype=object)
    )
    seq_col_arr = out[seq_col].astype("string").fillna("").str.upper().to_numpy()
    reads_arr = (
        pd.to_numeric(out[reads_key], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        if reads_key in out.columns
        else np.ones(len(out), dtype=float)
    )
    xs = out[x_key].to_numpy(dtype=float)
    ys = out[y_key].to_numpy(dtype=float)
    spots = out[spot_key].astype(str).to_numpy()

    keep_indices: list[int] = []
    comp_sizes: list[int] = []

    for lib_val in pd.unique(lib_col):
        lib_idx = np.flatnonzero(lib_col == lib_val)
        if len(lib_idx) < 2:
            keep_indices.extend(lib_idx.tolist())
            comp_sizes.extend([1] * len(lib_idx))
            continue
        if radius_um is None:
            uniq_sp = pd.DataFrame({"s": spots[lib_idx], "x": xs[lib_idx], "y": ys[lib_idx]}).drop_duplicates("s")
            if len(uniq_sp) >= 2:
                pts = uniq_sp[["x", "y"]].to_numpy(dtype=float)
                dists, _ = cKDTree(pts).query(pts, k=2)
                pos_d = dists[:, 1]
                pos_d = pos_d[np.isfinite(pos_d) & (pos_d > 0)]
                thr = float(np.clip(1.5 * np.median(pos_d), 1.0, 150.0)) if len(pos_d) else 15.0
            else:
                thr = 15.0
        else:
            thr = float(radius_um)

        # Group by (locus, sequence)
        by_seq: dict[tuple[str, str], list[int]] = defaultdict(list)
        for p in lib_idx:
            s_val = str(seq_col_arr[p])
            if not s_val:
                keep_indices.append(int(p))
                comp_sizes.append(1)
            else:
                by_seq[(str(loc_col[p]), s_val)].append(int(p))

        for plist in by_seq.values():
            if len(plist) == 1:
                keep_indices.append(plist[0])
                comp_sizes.append(1)
                continue
            pts = np.column_stack([xs[plist], ys[plist]])
            pairs = cKDTree(pts).query_pairs(thr, output_type="ndarray")
            if len(pairs) == 0:
                keep_indices.extend(plist)
                comp_sizes.extend([1] * len(plist))
                continue
            adj = coo_matrix(
                (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                shape=(len(plist), len(plist)),
            )
            _, comp = connected_components(adj, directed=False)
            for cid in np.unique(comp):
                mem_local = np.flatnonzero(comp == cid)
                mem = [plist[k] for k in mem_local]
                if len(mem) == 1:
                    keep_indices.append(mem[0])
                    comp_sizes.append(1)
                else:
                    cx = float(np.mean(xs[mem]))
                    cy = float(np.mean(ys[mem]))
                    best_p = max(
                        mem,
                        key=lambda p: (
                            reads_arr[p],
                            -((xs[p] - cx) ** 2 + (ys[p] - cy) ** 2),
                            spots[p],
                        ),
                    )
                    keep_indices.append(best_p)
                    comp_sizes.append(len(mem))

    order = np.argsort(keep_indices, kind="stable")
    sel = [keep_indices[k] for k in order]
    sizes = [comp_sizes[k] for k in order]
    res = out.iloc[sel].copy().reset_index(drop=True)
    res["n_collapsed_neighbors"] = np.asarray(sizes, dtype=np.int64)
    res.attrs["spaclone"] = {
        **dict(air.attrs.get("spaclone", {})),
        "collapse_neighbor_bleedover": {
            "radius_um": float(radius_um) if radius_um is not None else -1.0,
            "n_in": int(len(air)),
            "n_out": int(len(res)),
            "n_removed": int(len(air) - len(res)),
        },
    }
    return res


# --------------------------------------------------------------------------------------------- 5. Front-door pipeline


def _infer_technology(air: pd.DataFrame, *, spot_key: str = S.SPOT) -> Literal["r2c2", "ont", "pacbio_hifi"]:
    if "r2c2_repeats" in air.columns or "descrsR1" in air.columns:
        return "r2c2"
    if "lr_subread_count" in air.columns and air["lr_subread_count"].notna().any():
        return "r2c2"
    # High read-per-UMI or read-per-spot redundancy without intramolecular consensus -> ONT (SIRUP-style)
    if S.UMI in air.columns and spot_key in air.columns and len(air) > 0:
        med_v = float(air["lr_v_aligned_nt"].median()) if "lr_v_aligned_nt" in air.columns else 0.0
        n_umi = int(air.groupby([spot_key, S.UMI], dropna=False).ngroups)
        reads_per_umi = len(air) / max(n_umi, 1)
        if reads_per_umi >= 2.5:
            return "ont"
        if med_v >= 220:
            return "pacbio_hifi"
    return "r2c2"


def preprocess_long_read(
    data: pd.DataFrame | SpatialAIR,
    *,
    technology: Literal["auto", "r2c2", "ont", "pacbio_hifi"] = "auto",
    receptor: Literal["all", "bcr", "tcr"] = "all",
    consensus_level: Literal["auto", "umi", "spot", "two_stage", "none"] = "auto",
    umi_identity: float = 0.95,
    spot_identity: float = 0.95,
    consensus_freq: float = 0.51,
    min_consensus_count: int | Literal["auto"] = "auto",
    polish_same_clone_spot: bool = True,
    top_per_spot: bool = False,
    min_subreads: int | Literal["auto"] = "auto",
    min_v_aligned_nt: int | Literal["auto"] = "auto",
    min_j_aligned_nt: int = 10,
    max_v_indels: int = 0,
    max_gap_bcr: int = 15,
    max_gap_tcr: int = 24,
    max_c_error_rate: float | None = None,
    mask_snps: bool = True,
    germline_snps: pd.DataFrame | Iterable[tuple[str, int, str]] | None = None,
    snp_min_clones: int = 5,
    snp_min_freq: float = 0.50,
    naive_libraries: Sequence[str] | None = None,
    chimera_mut_thresh: int = 6,
    chimera_window: int = 10,
    rescue_tcr_v_indels: bool = True,
    collapse_tcr_satellites: bool = False,
    collapse_neighbors: bool = False,
    neighbor_radius_um: float | None = None,
    filter_to: Literal["clone", "shm", "none"] = "clone",
    mixcr_v_alignment: str = "v_alignment_mixcr",
    spot_key: str = S.SPOT,
    locus_key: str = S.LOCUS,
    clone_key: str = S.CLONE,
    reads_key: str = S.READS,
) -> LongReadResult:
    """End-to-end long-read preprocessing for spatial BCR and TCR repertoires.

    Combines UMI-collision-aware consensus (SIRUP), quality-ranked representative selection, non-destructive
    same-clone spot polishing, full-V(D)J productivity checking, coverage-aware empirical germline SNP masking
    (applied *before* chimera filtering so strain-polymorphic alleles are not falsely discarded), sliding-window
    PCR chimera screening and task-stratified QC flags (``lr_pass_clone``, ``lr_pass_shm``, ``lr_pass_lineage``).

    Parameters
    ----------
    data
        Read-level or molecule-level receptor ``DataFrame``, or :class:`~spaclone.io.SpatialAIR`.
    technology
        Sequencing platform preset:

        * ``"auto"``: detects R2C2/C3POa headers (``"r2c2"``), multi-read unpolished ONT (``"ont"``) or full-length
          high-accuracy reads (``"pacbio_hifi"``);
        * ``"r2c2"``: AIR-SPACE / C3POa intramolecular consensus (``consensus_level="umi"``,
          ``min_consensus_count=1``, ``min_subreads=1``, ``min_v_aligned_nt=100``, hybrid spot polishing);
        * ``"ont"``: SIRUP-style two-stage UMI + spot consensus for unpolished 1D ONT reads
          (``consensus_level="two_stage"``, ``min_consensus_count=2``, ``min_subreads=0``, ``min_v_aligned_nt=100``);
        * ``"pacbio_hifi"``: HiFi / Spatial VDJ (``consensus_level="umi"``, ``min_consensus_count=1``,
          ``min_subreads=0``, ``min_v_aligned_nt=200``).
    receptor
        Keep ``"all"`` chains, ``"bcr"`` (``IGH``/``IGK``/``IGL``) or ``"tcr"`` (``TRA``/``TRB``/``TRG``/``TRD``).
    consensus_level, umi_identity, spot_identity, consensus_freq, min_consensus_count, polish_same_clone_spot, top_per_spot
        Passed to :func:`consensus_long_reads` (``consensus_level="none"`` skips consensus).
    min_subreads
        Minimum R2C2/C3POa subread repeat count for singleton molecules (molecules with ``consensus_count >= 2``
        always pass; ignored when ``lr_subread_count`` is missing). ``"auto"`` uses ``1`` for ``"r2c2"`` and ``0``
        otherwise.
    min_v_aligned_nt, min_j_aligned_nt, max_v_indels, max_gap_bcr, max_gap_tcr, max_c_error_rate
        Quality thresholds defining ``lr_pass_clone`` and ``lr_pass_shm``.
    mask_snps, germline_snps, snp_min_clones, snp_min_freq, naive_libraries
        Coverage-aware empirical germline SNP discovery (:func:`discover_germline_snps`) and masking
        (:func:`mask_germline_snps`), executed *before* chimera flagging.
    chimera_mut_thresh, chimera_window
        Sliding-window chimera filter (``>= chimera_mut_thresh`` substitutions within ``chimera_window`` nt).
    rescue_tcr_v_indels
        Because mature TCRs do not undergo SHM, keep TCR clones with valid IMGT CDR3 junctions in ``lr_pass_clone``
        even when an upstream V-region homopolymer indel occurred (SHM evaluation remains indel-free).
    collapse_tcr_satellites
        Optionally merge 1-aa TCR sequencing-error satellite clonotypes via :func:`spaclone.pp.merge_error_variants`.
    collapse_neighbors, neighbor_radius_um
        Optionally collapse spatially adjacent identical-sequence bleedover spots via
        :func:`collapse_neighbor_bleedover`.
    filter_to
        Which records to retain in ``result.air``: ``"clone"`` (default: keeps all ``lr_pass_clone`` records for
        clonal diversity, TCR and CSR mapping while marking SHM-clean records in ``lr_pass_shm``), ``"shm"``
        (strictly SHM-evaluable records only), or ``"none"`` (keep every post-consensus record with QC flags).
    mixcr_v_alignment, spot_key, locus_key, clone_key, reads_key
        Column names.

    Returns
    -------
    LongReadResult
    """
    if technology not in ("auto", "r2c2", "ont", "pacbio_hifi"):
        raise ValueError(f"technology must be 'auto', 'r2c2', 'ont' or 'pacbio_hifi', got {technology!r}")
    if receptor not in ("all", "bcr", "tcr"):
        raise ValueError(f"receptor must be 'all', 'bcr' or 'tcr', got {receptor!r}")
    if filter_to not in ("clone", "shm", "none"):
        raise ValueError(f"filter_to must be 'clone', 'shm' or 'none', got {filter_to!r}")

    if isinstance(data, SpatialAIR):
        air_in, gex_obj, source_meta = data.air.copy(), data.gex, dict(data.meta)
    elif isinstance(data, pd.DataFrame):
        air_in, gex_obj, source_meta = data.copy(), None, {}
    else:
        raise TypeError(f"data must be a DataFrame or SpatialAIR, got {type(data).__name__}")

    eff_spot_key = (
        "cell_id"
        if (spot_key == S.SPOT and spot_key not in air_in.columns and "cell_id" in air_in.columns)
        else spot_key
    )
    report_rows: list[dict[str, Any]] = []

    def _rec(step: int, rule: str, frame: pd.DataFrame, prev_n: int | None = None) -> int:
        n_r = len(frame)
        n_sp = int(frame[eff_spot_key].nunique()) if (eff_spot_key in frame.columns and n_r) else 0
        n_cl = int(frame[clone_key].nunique()) if (clone_key in frame.columns and n_r) else 0
        report_rows.append(
            {
                "step": step,
                "rule": rule,
                "records": n_r,
                "spots": n_sp,
                "clones": n_cl,
                "removed": 0 if prev_n is None else int(prev_n - n_r),
            }
        )
        return n_r

    prev = _rec(0, "input", air_in)

    # Receptor subsetting (keep TCRs temporarily for SNP discovery if mask_snps=True and receptor='bcr')
    air_qc = long_read_qc(
        air_in,
        mixcr_v_alignment=mixcr_v_alignment,
        chimera_mut_thresh=chimera_mut_thresh,
        chimera_window=chimera_window,
    )
    tech_used = _infer_technology(air_qc, spot_key=eff_spot_key) if technology == "auto" else technology

    # Resolve technology-adaptive defaults
    eff_level: Literal["umi", "spot", "two_stage", "none"]
    if consensus_level == "auto":
        eff_level = "two_stage" if tech_used == "ont" else "umi"
    else:
        eff_level = consensus_level
    eff_min_cc = (2 if tech_used == "ont" else 1) if min_consensus_count == "auto" else int(min_consensus_count)
    eff_min_sub = (1 if tech_used == "r2c2" else 0) if min_subreads == "auto" else int(min_subreads)
    eff_min_v = (200 if tech_used == "pacbio_hifi" else 100) if min_v_aligned_nt == "auto" else int(min_v_aligned_nt)

    # Stage 1: Consensus
    step_i = 1
    if eff_level != "none" and len(air_qc):
        air_cons = consensus_long_reads(
            air_qc,
            level=eff_level,
            umi_identity=umi_identity,
            spot_identity=spot_identity,
            consensus_freq=consensus_freq,
            min_consensus_count=eff_min_cc,
            require_productive=True,
            quality_rank=True,
            polish_same_clone_spot=polish_same_clone_spot,
            top_per_spot=top_per_spot,
            rescue_tcr_v_indels=rescue_tcr_v_indels,
            chimera_mut_thresh=chimera_mut_thresh,
            chimera_window=chimera_window,
            mixcr_v_alignment=mixcr_v_alignment,
            spot_key=eff_spot_key,
            locus_key=locus_key,
            reads_key=reads_key,
        )
        prev = _rec(step_i, f"consensus ({eff_level}, min_cc={eff_min_cc})", air_cons, prev)
        step_i += 1
    else:
        air_cons = air_qc

    # Stage 2: Empirical germline SNP discovery & masking BEFORE chimera filtering!
    snp_df = pd.DataFrame(
        columns=["source", "v_gene", "pos", "ref", "alt", "clones_with_alt", "clones_covering", "freq"]
    )
    if mask_snps and len(air_cons):
        if germline_snps is not None:
            if isinstance(germline_snps, pd.DataFrame):
                snp_df = germline_snps.copy()
            else:
                snp_df = pd.DataFrame(
                    [
                        {
                            "source": "given",
                            "v_gene": v,
                            "pos": int(p),
                            "ref": "",
                            "alt": a,
                            "clones_with_alt": np.nan,
                            "clones_covering": np.nan,
                            "freq": np.nan,
                        }
                        for v, p, a in germline_snps
                    ]
                )
        else:
            # Restrict discovery pool to subread-supported, indel-free records so sequencing errors never look like SNPs
            reads_for_sub = (
                pd.to_numeric(air_cons[reads_key], errors="coerce").fillna(1.0).to_numpy(dtype=float)
                if reads_key in air_cons.columns
                else np.ones(len(air_cons), dtype=float)
            )
            sub_ok = (
                air_cons["lr_subread_count"].isna().to_numpy()
                | (air_cons["lr_subread_count"].to_numpy(dtype=float) >= eff_min_sub)
                | (reads_for_sub >= 2)
            )
            snp_df = discover_germline_snps(
                air_cons.loc[sub_ok],
                min_covering_clones=snp_min_clones,
                min_freq=snp_min_freq,
                min_v_aligned_nt=eff_min_v,
                max_v_indels=max_v_indels,
                naive_libraries=naive_libraries,
                mixcr_v_alignment=mixcr_v_alignment,
                locus_key=locus_key,
            )
        if len(snp_df):
            air_cons = mask_germline_snps(air_cons, snp_df, mixcr_v_alignment=mixcr_v_alignment)
            # Re-evaluate substitutions & chimeras AFTER germline SNP masking!
            air_cons = long_read_qc(
                air_cons,
                mixcr_v_alignment=mixcr_v_alignment,
                chimera_mut_thresh=chimera_mut_thresh,
                chimera_window=chimera_window,
            )
        else:
            air_cons["lr_snps_masked"] = np.zeros(len(air_cons), dtype=np.int64)
    else:
        air_cons["lr_snps_masked"] = np.zeros(len(air_cons), dtype=np.int64)

    # Subset to requested receptor class AFTER using TCRs as negative controls for SNP discovery
    if receptor != "all" and locus_key in air_cons.columns:
        want = S.BCR_LOCI if receptor == "bcr" else S.TCR_LOCI
        air_cons = air_cons[air_cons[locus_key].astype("string").str.upper().isin(want).fillna(False)].reset_index(
            drop=True
        )
        prev = _rec(step_i, f"receptor ({receptor})", air_cons, prev)
        step_i += 1

    # Stage 3: Task-stratified QC flags
    n_c = len(air_cons)
    loc_u = (
        air_cons[locus_key].astype("string").fillna("").str.upper().to_numpy()
        if locus_key in air_cons.columns
        else np.full(n_c, "", dtype=object)
    )
    is_bcr = np.isin(loc_u, S.BCR_LOCI)
    is_tcr = np.isin(loc_u, S.TCR_LOCI)
    reads_c = (
        pd.to_numeric(air_cons[reads_key], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        if reads_key in air_cons.columns
        else np.ones(n_c, dtype=float)
    )
    valid_cdr3 = (
        np.asarray(is_valid_junction(air_cons[S.JUNCTION_AA]), dtype=bool)
        if S.JUNCTION_AA in air_cons.columns
        else np.ones(n_c, dtype=bool)
    )
    sub_arr = air_cons["lr_subread_count"].to_numpy(dtype=float)
    subread_ok = (~np.isfinite(sub_arr)) | (sub_arr >= eff_min_sub) | (reads_c >= 2)
    has_j_info = ("j_alignment_mixcr" in air_cons.columns) or ("j_sequence_alignment" in air_cons.columns)
    j_ok = (
        air_cons["lr_j_aligned_nt"].to_numpy(dtype=np.int64) >= min_j_aligned_nt
        if has_j_info
        else np.ones(n_c, dtype=bool)
    )
    gap_lim = np.where(is_bcr, max_gap_bcr, max_gap_tcr)
    gap_ok = air_cons["lr_v_max_indel"].to_numpy(dtype=np.int64) <= gap_lim
    c_arr = air_cons["lr_c_error_rate"].to_numpy(dtype=float)
    c_ok = (
        np.ones(n_c, dtype=bool) if max_c_error_rate is None else ((~np.isfinite(c_arr)) | (c_arr <= max_c_error_rate))
    )
    not_chim = ~air_cons["lr_chimera"].to_numpy(dtype=bool)
    full_prod = air_cons["lr_full_productive"].to_numpy(dtype=bool)

    prod_for_clone = full_prod | (is_tcr & valid_cdr3) if rescue_tcr_v_indels else full_prod
    pass_clone = valid_cdr3 & prod_for_clone & subread_ok & j_ok & gap_ok & not_chim & c_ok
    pass_shm = (
        pass_clone
        & full_prod
        & (air_cons["lr_v_indels"].to_numpy(dtype=np.int64) <= max_v_indels)
        & (air_cons["lr_v_aligned_nt"].to_numpy(dtype=np.int64) >= eff_min_v)
    )
    pass_lineage = pass_shm & (loc_u == "IGH")

    air_cons["lr_pass_clone"] = pass_clone
    air_cons["lr_pass_shm"] = pass_shm
    air_cons["lr_pass_lineage"] = pass_lineage

    if filter_to == "clone":
        out = air_cons.loc[pass_clone].copy().reset_index(drop=True)
        prev = _rec(step_i, "long-read QC (clone / isotype pass)", out, prev)
        step_i += 1
    elif filter_to == "shm":
        out = air_cons.loc[pass_shm].copy().reset_index(drop=True)
        prev = _rec(step_i, "long-read QC (strict SHM pass)", out, prev)
        step_i += 1
    else:
        out = air_cons.copy().reset_index(drop=True)
        prev = _rec(step_i, "long-read QC flags added (unfiltered)", out, prev)
        step_i += 1

    # Optional TCR 1-aa error-satellite merging (exploiting zero-SHM prior on TCRs)
    if collapse_tcr_satellites and len(out) and locus_key in out.columns and clone_key in out.columns:
        from spaclone.pp.variants import merge_error_variants

        tcr_m = out[locus_key].astype("string").str.upper().isin(S.TCR_LOCI).fillna(False).to_numpy()
        if tcr_m.sum() >= 2:
            tcr_merged, _ = merge_error_variants(
                out.loc[tcr_m],
                heavy_loci=(),
                light_max_share=0.05,
                max_aa_diff=1,
                recollapse=False,
                clone_key=clone_key,
                locus_key=locus_key,
                reads_key=reads_key,
                spot_key=eff_spot_key,
            )
            out = pd.concat([out.loc[~tcr_m], tcr_merged], ignore_index=True)
            prev = _rec(step_i, "TCR 1-aa error satellite merging", out, prev)
            step_i += 1

    # Optional neighbor bleedover collapsing (SIRUP collapseIdenticalNeighbors)
    if collapse_neighbors and len(out) >= 2:
        out = collapse_neighbor_bleedover(
            out,
            radius_um=neighbor_radius_um,
            reads_key=reads_key,
            spot_key=eff_spot_key,
            locus_key=locus_key,
        )
        prev = _rec(step_i, "collapse identical neighbor bleedover", out, prev)
        step_i += 1

    params: dict[str, Any] = {
        "technology": technology,
        "technology_used": tech_used,
        "receptor": receptor,
        "consensus_level": eff_level,
        "umi_identity": float(umi_identity),
        "spot_identity": float(spot_identity),
        "consensus_freq": float(consensus_freq),
        "min_consensus_count": int(eff_min_cc),
        "min_subreads": int(eff_min_sub),
        "min_v_aligned_nt": int(eff_min_v),
        "min_j_aligned_nt": int(min_j_aligned_nt),
        "max_v_indels": int(max_v_indels),
        "polish_same_clone_spot": bool(polish_same_clone_spot),
        "top_per_spot": bool(top_per_spot),
        "mask_snps": bool(mask_snps),
        "n_snps_masked": int(len(snp_df)),
        "filter_to": filter_to,
        "n_in": int(len(air_in)),
        "n_out": int(len(out)),
        "n_pass_clone": int(out["lr_pass_clone"].sum()) if len(out) else 0,
        "n_pass_shm": int(out["lr_pass_shm"].sum()) if len(out) else 0,
        "n_pass_lineage": int(out["lr_pass_lineage"].sum()) if len(out) else 0,
    }
    out.attrs["spaclone"] = {
        **dict(air_in.attrs.get("spaclone", {})),
        "level": "spot_consensus" if eff_level in ("spot", "two_stage") else "molecule",
        "long_read": params,
    }
    if isinstance(out.attrs["spaclone"].get("long_read_input"), dict):  # the reader's detection record
        out.attrs["spaclone"]["long_read_input"] = {**out.attrs["spaclone"]["long_read_input"], "preprocessed": True}
    report = pd.DataFrame(report_rows)
    return LongReadResult(
        air=out,
        gex=gex_obj,
        report=report,
        snps=snp_df,
        params=params,
        _source_meta=source_meta,
    )
