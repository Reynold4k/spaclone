"""LongReadDataWarning: long-read receptor data are recognised when read and before SHM and trees.

Short-read data and long-read data that went through ``pp.preprocess_long_read`` give no warning, an unclear table
gives none either, and no result changes.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import spaclone
from spaclone import _longread_hint as LR
from spaclone import bcr, io, pp

DATA = Path(__file__).resolve().parent / "_data"
CT = DATA / "airspace_mini_ovp_clone_table.txt"
TUTORIAL = "https://reynold4k.github.io/spaclone/tutorials/10_shortread_vs_longread_preprocessing.html"


def _beads():
    """36 tissue beads on a 6 x 6 grid, one low-count bead and one isolated bead (as in test_io_airspace)."""
    g = np.arange(6) * 10.0
    xx, yy = np.meshgrid(g, g)
    bc = [f"BEAD{i:03d}" for i in range(36)] + ["BEAD098", "BEAD099"]
    x, y = np.r_[xx.ravel(), 25.0, 5000.0], np.r_[yy.ravel(), 25.0, 5000.0]
    counts = np.full((38, 3), 50.0, np.float32)
    counts[36] = 10
    obs = pd.DataFrame({"barcode": bc, "x": x, "y": y}, index=bc)
    return ad.AnnData(X=sp.csc_matrix(counts), obs=obs, var=pd.DataFrame(index=["Igkc", "Ighm", "Actb"]))


def _caught(fn, *args, **kwargs):
    """Call ``fn`` and return its result with the LongReadDataWarnings it issued (every one, none filtered)."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [w for w in rec if issubclass(w.category, spaclone.LongReadDataWarning)]


def _visium_gex(bcs):
    gex = ad.AnnData(
        X=sp.csr_matrix(np.ones((len(bcs), 2), dtype=np.float32)),
        obs=pd.DataFrame({"in_tissue": [True] * len(bcs)}, index=pd.Index(bcs, dtype=str)),
        var=pd.DataFrame(index=pd.Index(["IGHG1", "CD19"], dtype=str)),
    )
    gex.obsm["spatial"] = np.column_stack([np.arange(len(bcs)) * 100.0, np.zeros(len(bcs))])
    gex.uns["spaclone_unit"] = {"um_per_unit": 1.0, "rule": "test um"}
    return gex


def _sirup(cc_bc_umi=True):
    df = pd.DataFrame(
        {
            "sequence_id": ["9,AAACAAGTATCTCCCA", "3,AAACACCAATAACTGC"],
            "locus": ["IGH", "IGH"],
            "v_call": ["IGHV3-23*01", "IGHV1-69*01"],
            "j_call": ["IGHJ4*02", "IGHJ6*02"],
            "c_call": ["IGHG1", "IGHM"],
            "junction_aa": ["CARDRGMDVW", "CARGYYYYYMDVW"],
            "productive": ["T", "T"],
            "consensus_count": [3, 2],
            "n_productive_reads": [3, 2],
        }
    )
    if cc_bc_umi:
        df["cc_bc_umi"] = [3, 2]
    return df


def _mixcr_shm_records():
    """Four IGH records with MiXCR V alignments (as in test_pp_longread)."""
    return pd.DataFrame(
        {
            "v_call": ["IGHV1-1*00"] * 4,
            "c_call": ["IGHG1"] * 4,
            "locus": ["IGH"] * 4,
            "consensus_count": [1.0] * 4,
            "v_alignment_mixcr": [
                "100|300|390|0|200|SA150GSC160TSG170A|1800.0",
                "100|300|390|0|200|DC120SA150GSC160TSG170A|1700.0",
                "100|300|390|0|200|SA120GSC121TSG122AST123CSA125GSC127T|1400.0",
                "100|300|390|0|200|SA160GSC180TSG200AST220C|1800.0",
            ],
        }
    )


# ------------------------------------------------------------------------------------------------- readers: warn


def test_read_airspace_warns_once_and_records_the_evidence():
    sa, ws = _caught(io.read_airspace, _beads(), CT)
    assert len(ws) == 1
    w = ws[0].message
    assert w.technology == "r2c2" and "AIR-SPACE clone table" in w.evidence[0]
    text = str(w)
    assert text.startswith("read_airspace: long-read receptor data (R2C2 nanopore")
    assert "spaclone.pp.preprocess_long_read(data, technology='r2c2')" in text and TUTORIAL in text
    assert ws[0].filename == __file__  # points at the user's call
    rec = sa.meta["io"]["long_read_input"]
    assert rec["technology"] == "r2c2" and rec["preprocessed"] is False and rec["tutorial"] == TUTORIAL
    assert sa.air.attrs["spaclone"]["long_read_input"]["technology"] == "r2c2"
    assert sa.gex.uns["spaclone"]["long_read_input"]["technology"] == "r2c2"


def test_read_of_an_airspace_pair_warns_once(tmp_path):
    h5 = tmp_path / "GSM0000001_adata_D99_with_image_raw_counts.h5ad"
    _beads().write_h5ad(h5)
    ct = tmp_path / "GSM0000002_D99_ovp_clone_table.txt"
    ct.write_text(CT.read_text())
    sa, ws = _caught(spaclone.read, h5, ct)
    assert len(ws) == 1 and ws[0].message.technology == "r2c2"
    assert str(ws[0].message).startswith("read: ")
    assert sa.meta["io"]["long_read_input"]["technology"] == "r2c2"


def test_sirup_consensus_airr_warns_as_1d_nanopore(tmp_path):
    p = tmp_path / "sirup_bcr.tsv"
    _sirup().to_csv(p, sep="\t", index=False)
    bcs = ["AAACAAGTATCTCCCA-1", "AAACACCAATAACTGC-1", "AAACAGCTTTCAGAAG-1"]
    sa, ws = _caught(io.read, _visium_gex(bcs), p)
    assert len(ws) == 1 and ws[0].message.technology == "ont"
    assert "SIRUP consensus AIRR table" in str(ws[0].message)
    assert sa.meta["io"]["long_read_input"]["technology"] == "ont"
    tab, ws = _caught(io.read_receptors, p)
    assert len(ws) == 1 and tab.attrs["spaclone"]["io"]["long_read_input"]["technology"] == "ont"


def test_lr_spatial_vdj_matrix_warns_as_pacbio_hifi_and_sr_does_not():
    clones = pd.DataFrame(
        {
            "cloneId": [0, 1],
            "cloneCount": [100, 50],
            "allVHitsWithScore": ["IGHV3-23*00(1200)", "TRBV7-9*00(800)"],
            "allJHitsWithScore": ["IGHJ4*00(200)", "TRBJ2-1*00(170)"],
            "allCHitsWithScore": ["IGHG1*00(900)", "TRBC2*00(600)"],
            "aaSeqCDR3": ["CARDRGMDVW", "CASSLGGNEQFF"],
            "nSeqCDR3": ["TGTGCGAGAGATCGGGGTATGGACGTCTGG", "TGTGCCAGCAGCTTAGGGGGGAATGAGCAGTTCTTC"],
        }
    )
    bcs = ["AAACAAGTATCTCCCA", "AAACACCAATAACTGC", "AAACAGCTTTCAGAAG"]
    lr = pd.DataFrame({"st_barcode": bcs, "0": [3, 0, 1], "1": [0, 2, 0]})
    tab, ws = _caught(io.read_spatial_vdj, None, clones, lr)
    assert len(ws) == 1 and ws[0].message.technology == "pacbio_hifi"
    assert tab.attrs["spaclone"]["io"]["long_read_input"]["technology"] == "pacbio_hifi"
    sr = pd.DataFrame({"Unnamed: 0": ["clonotype0", "clonotype1"], **{b + "-1": [2, 1] for b in bcs}})
    tab, ws = _caught(io.read_spatial_vdj, None, clones, sr, count_type="reads")
    assert not ws and "long_read_input" not in tab.attrs["spaclone"]["io"]


# ------------------------------------------------------------------------------------------------- readers: quiet


def test_short_read_and_unclear_tables_give_no_warning(tmp_path):
    tab, ws = _caught(io.read_receptors, DATA / "airr_stereoir_bcr.tsv")  # TRUST4 on Stereo-seq (short reads)
    assert not ws and "long_read_input" not in tab.attrs["spaclone"]["io"]
    # a LongAIRR-style AIRR table carries no documented long-read signature: no guess, no warning
    sa, ws = _caught(io.read_airr, DATA / "airr_longairr.tsv", coords=("x", "y"), spot_key="spbcid", scale_um=2.0)
    assert not ws and "long_read_input" not in sa.air.attrs["spaclone"]
    # comma sequence ids without SIRUP's cc_bc_umi column are not SIRUP
    p = tmp_path / "not_sirup.tsv"
    _sirup(cc_bc_umi=False).to_csv(p, sep="\t", index=False)
    tab, ws = _caught(io.read_receptors, p)
    assert not ws


def test_detect_frame_needs_the_documented_signature():
    c3poa = pd.DataFrame({"descrsR1": [">u1_28.5_5000_12_1200_900_racon|1", ">u2_25.0_2000_0_1500_1200|2"]})
    rec = LR.detect_frame(c3poa)
    assert rec["technology"] == "r2c2" and "racon-polished" in rec["evidence"][0]
    assert LR.detect_frame(pd.DataFrame({"descrsR1": ["read one", "read two"]})) is None
    assert LR.detect_frame(pd.DataFrame({"r2c2_repeats": [3.0]}))["technology"] == "r2c2"
    assert LR.detect_frame(_sirup())["technology"] == "ont"
    assert LR.detect_frame(_sirup(cc_bc_umi=False)) is None
    assert LR.detect_frame(pd.DataFrame()) is None


def test_the_warning_is_easy_to_silence():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=spaclone.LongReadDataWarning)
        io.read_airspace(_beads(), CT)
    assert not [w for w in rec if issubclass(w.category, spaclone.LongReadDataWarning)]
    assert issubclass(spaclone.LongReadDataWarning, UserWarning)


# ------------------------------------------------------------------------------------------------- analyses


def test_shm_warns_once_on_raw_long_reads_and_numbers_do_not_change():
    kw = {"mixcr_alignment": "v_alignment_mixcr", "baseline": None, "min_reads": 1, "min_aligned_nt": 100}
    short, ws = _caught(bcr.shm, _mixcr_shm_records(), **kw)
    assert not ws
    raw = _mixcr_shm_records()
    raw.attrs["spaclone"] = {"long_read_input": LR.evidence("r2c2", "test reader record")}
    res, ws = _caught(bcr.shm, raw, **kw)
    assert len(ws) == 1 and str(ws[0].message).startswith("shm: long-read receptor records (R2C2 nanopore")
    res.attrs, short.attrs = {}, {}
    pd.testing.assert_frame_equal(res, short)
    done = raw.copy()
    done["lr_pass_shm"] = True
    _, ws = _caught(bcr.shm, done, **kw)
    assert not ws


def test_longread_trees_warn_once_unless_preprocessed():
    specs = [
        ("S1", 0.0, "150|320|390|0|170|SA200GSC240T|1600.0"),
        ("S2", 10.0, "100|320|390|0|220|SA200GSC240T|2100.0"),
        ("S3", 20.0, "150|320|390|0|170|SA200GSC240T|1590.0"),
        ("S4", 30.0, "120|320|390|0|200|SA200GSG260A|1900.0"),
        ("S5", 40.0, "160|320|390|0|160|SA200GSG260A|1500.0"),
    ]
    df = pd.DataFrame(
        [
            {"spot_id": s, "x_um": x, "y_um": 0.0, "locus": "IGH", "clone_id": "C1", "v_call": "IGHV1-1*00",
             "j_call": "IGHJ2*00", "consensus_count": 1.0, "v_alignment_mixcr": a,
             "descrsR1": f">u{i}_28.0_4000_5_1000_800_racon|{i}"}
            for i, (s, x, a) in enumerate(specs)
        ]
    )  # fmt: skip
    kw = {"min_aligned_nt": 100, "max_indels": 0, "noise_min_spots": 2, "min_tips": 3, "rng": 0}
    trees, ws = _caught(bcr.build_longread_trees, df, **kw)
    assert len(ws) == 1 and str(ws[0].message).startswith("build_longread_trees: ")
    done = df.copy()
    done["lr_pass_lineage"] = True
    trees2, ws = _caught(bcr.build_longread_trees, done, **kw)
    assert not ws
    assert list(trees) == list(trees2) and trees["C1"].score == pytest.approx(trees2["C1"].score)


def test_preprocessed_long_reads_are_not_warned_about(tmp_path):
    M = pd.read_csv(CT, sep="\t", dtype=str, keep_default_na=False)
    M["allVAlignments"] = "100|260|390|0|160||1600.0"
    M["allJAlignments"] = "0|40|50|160|200||400.0"
    M["descrsR1"] = ">u_28.0_4000_5_1000_800_racon|1"
    path = tmp_path / "lr_ovp_clone_table.txt"
    M.to_csv(path, sep="\t", index=False)
    raw, ws = _caught(io.read_airspace, _beads(), path, long_read_qc=True)
    assert len(ws) == 1 and "C3POa 'descrsR1' read headers" in str(ws[0].message)
    lr, ws = _caught(pp.preprocess_long_read, raw, technology="r2c2", filter_to="none")
    assert not ws
    assert lr.air.attrs["spaclone"]["long_read_input"]["preprocessed"] is True
    _, ws = _caught(bcr.shm, lr.air, mixcr_alignment="v_alignment_mixcr", baseline=None, min_reads=1,
                    min_aligned_nt=100)  # fmt: skip
    assert not ws
