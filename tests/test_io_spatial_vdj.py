"""Tests for Spatial VDJ paired clonotype/matrix reader, Xenium V-gene probes, and real-world IO edge cases."""

import gzip
import io as _io
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spaclone import bcr, io


def _write_visium_raw_only(folder: Path, barcodes: list[str]) -> Path:
    """Minimal Space Ranger folder with raw_feature_bc_matrix.h5 only (no filtered_feature_bc_matrix.h5)."""
    outs = folder / "outs"
    (outs / "spatial").mkdir(parents=True)
    genes = ["IGHG1", "IGHM", "CD19", "MS4A1", "TRBC1"]
    n_obs, n_var = len(barcodes), len(genes)
    X = sparse.csc_matrix(np.ones((n_var, n_obs), dtype=np.int32))
    with h5py.File(outs / "raw_feature_bc_matrix.h5", "w") as h:
        m = h.create_group("matrix")
        m.create_dataset("data", data=X.data)
        m.create_dataset("indices", data=X.indices)
        m.create_dataset("indptr", data=X.indptr)
        m.create_dataset("shape", data=np.array([n_var, n_obs], dtype=np.int64))
        m.create_dataset("barcodes", data=np.array([b.encode() for b in barcodes]))
        f = m.create_group("features")
        f.create_dataset("id", data=np.array([f"ENSG{i:06d}".encode() for i in range(n_var)]))
        f.create_dataset("name", data=np.array([g.encode() for g in genes]))
        f.create_dataset("feature_type", data=np.array([b"Gene Expression"] * n_var))
    rows = []
    for i, bc in enumerate(barcodes):
        in_t = 1 if i < len(barcodes) - 1 else 0
        r = i // 4
        c = (i % 4) * 2 + (r % 2)
        rows.append([bc, in_t, r, c, 100.0 * r * 1.5, 100.0 * c * 0.75])
    pd.DataFrame(rows).to_csv(outs / "spatial" / "tissue_positions_list.csv", index=False, header=False)
    (outs / "spatial" / "scalefactors_json.json").write_text(
        '{"spot_diameter_fullres": 95.0, "tissue_hires_scalef": 0.1}', encoding="utf-8"
    )
    return outs


def _mixcr_clones() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cloneId": [0, 1, 2],
            "cloneCount": [100, 50, 20],
            "allVHitsWithScore": ["IGHV3-23*00(1200)", "IGKV1-5*00(900)", "TRBV7-9*00(800)"],
            "allJHitsWithScore": ["IGHJ4*00(200)", "IGKJ1*00(180)", "TRBJ2-1*00(170)"],
            "allCHitsWithScore": ["IGHG1*00(900)", "IGKC*00(700)", "TRBC2*00(600)"],
            "aaSeqCDR3": ["CARDRGMDVW", "CQQYNSYPTF", "CASSLGGNEQFF"],
            "nSeqCDR3": [
                "TGTGCGAGAGATCGGGGTATGGACGTCTGG",
                "TGTCAACAGTATAATAGTTACCCCACTTTC",
                "TGTGCCAGCAGCTTAGGGGGGAATGAGCAGTTCTTC",
            ],
            "allVAlignments": ["0|200|300|0|200||1000.0", "0|180|280|0|180||900.0", "0|190|290|0|190||950.0"],
        }
    )


def test_read_spatial_vdj_both_orientations_and_raw_only_spaceranger(tmp_path):
    bases = "ACGT"
    bcs = [
        f"{bases[i % 4]}{bases[(i // 4) % 4]}{bases[(i * 3) % 4]}{bases[(i + 1) % 4]}ACGTACGTACGT-1" for i in range(12)
    ]
    outs = _write_visium_raw_only(tmp_path / "sr", bcs)

    # Space Ranger raw-only fallback works transparently in read_gex / read_spaceranger
    gex, info = io.read_gex(outs)
    assert info["format"] == "spaceranger"
    assert gex.n_obs == len(bcs) - 1  # off-tissue spot excluded when matrix="filtered" falls back to raw
    gex_raw = io.read_spaceranger(outs, matrix="raw")
    assert gex_raw.n_obs == len(bcs)

    clones_p = tmp_path / "clones.tsv"
    _mixcr_clones().to_csv(clones_p, sep="\t", index=False)

    # 1. LR-SpatialVDJ orientation: rows = 16-bp st_barcode (no -1), cols = cloneId
    lr_mat = pd.DataFrame(
        {
            "st_barcode": [b.split("-")[0] for b in bcs[:6]],
            "0": [10, 0, 4, 0, 2, 0],
            "1": [0, 5, 3, 0, 0, 1],
            "2": [0, 0, 0, 8, 0, 0],
        }
    )
    lr_p = tmp_path / "lr_umi.tsv"
    lr_mat.to_csv(lr_p, sep="\t", index=False)
    sa_lr = io.read_spatial_vdj(outs, clones_p, lr_p, count_type="umis", technology="PacBio HiFi LR-SpatialVDJ")
    assert sa_lr.meta["reader"] == "read_spatial_vdj"
    assert sa_lr.meta["spatial_vdj_orientation"] == "spots_by_clones"
    assert sa_lr.meta["level"] == "clone_spot"
    assert len(sa_lr.air) == 7
    assert set(sa_lr.air["locus"]) == {"IGH", "IGK", "TRB"}
    assert float(sa_lr.air["umi_count"].sum()) == 33.0

    # 2. SR-SpatialVDJ orientation: rows = clonotype<id>, cols = Visium barcode-1
    sr_mat = pd.DataFrame(
        {
            "Unnamed: 0": ["clonotype0", "clonotype2"],
            bcs[0]: [12, 0],
            bcs[1]: [0, 7],
            bcs[2]: [3, 5],
        }
    )
    sr_p = tmp_path / "sr_mat.csv"
    sr_mat.to_csv(sr_p, index=False)
    sa_sr = io.read_spatial_vdj(outs, clones_p, sr_p, count_type="reads", loci=("TRB",))
    assert sa_sr.meta["spatial_vdj_orientation"] == "clones_by_spots"
    assert set(sa_sr.air["locus"]) == {"TRB"}
    assert len(sa_sr.air) == 2
    assert float(sa_sr.air["consensus_count"].sum()) == 12.0

    # 3. Standalone (gex=None) returns tidy DataFrame
    df_only = io.read_spatial_vdj(None, clones_p, lr_p)
    assert isinstance(df_only, pd.DataFrame) and len(df_only) == 7


def test_xenium_parquet_gz_and_from_gene_probes(tmp_path):
    xdir = tmp_path / "xenium_geo"
    xdir.mkdir()
    cells = [f"cell_{i:04d}-1" for i in range(6)]
    genes = ["CD3D", "CD4", "TRAV1-2", "TRAV12-1", "TRBV7-9", "TRBV20-1", "IGHV3-23", "NegCtrl"]
    ftypes = ["Gene Expression"] * 7 + ["Negative Control Probe"]
    mat = np.array(
        [
            [5, 2, 0, 0, 0, 0],  # CD3D
            [3, 1, 0, 0, 0, 0],  # CD4
            [4, 0, 0, 0, 0, 0],  # TRAV1-2
            [1, 3, 0, 0, 0, 0],  # TRAV12-1
            [6, 0, 2, 0, 0, 0],  # TRBV7-9
            [2, 5, 0, 0, 0, 0],  # TRBV20-1
            [0, 0, 0, 9, 0, 0],  # IGHV3-23
            [1, 1, 1, 1, 1, 1],  # NegCtrl
        ],
        dtype=np.int32,
    )
    X = sparse.csc_matrix(mat)
    with h5py.File(xdir / "GSM0001_cell_feature_matrix.h5", "w") as h:
        m = h.create_group("matrix")
        m.create_dataset("data", data=X.data)
        m.create_dataset("indices", data=X.indices)
        m.create_dataset("indptr", data=X.indptr)
        m.create_dataset("shape", data=np.array(mat.shape, dtype=np.int64))
        m.create_dataset("barcodes", data=np.array([c.encode() for c in cells]))
        f = m.create_group("features")
        f.create_dataset("id", data=np.array([g.encode() for g in genes]))
        f.create_dataset("name", data=np.array([g.encode() for g in genes]))
        f.create_dataset("feature_type", data=np.array([t.encode() for t in ftypes]))

    cdf = pd.DataFrame(
        {
            "cell_id": cells,
            "x_centroid": np.arange(6, dtype=float) * 20.0,
            "y_centroid": np.arange(6, dtype=float) * 15.0,
            "transcript_counts": [21, 11, 2, 9, 0, 0],
            "control_probe_counts": [1] * 6,
        }
    )
    buf = _io.BytesIO()
    cdf.to_parquet(buf, index=False)
    with gzip.open(xdir / "GSM0001_cells.parquet.gz", "wb") as gz:
        gz.write(buf.getvalue())

    sn = io.sniff(xdir)
    assert sn.ok and sn.format == "xenium"
    sa_all = io.from_gene_probes(xdir, min_counts=1)
    assert sa_all.meta["level"] == "v_gene_probe"
    assert sa_all.meta["molecule_level"] is False
    assert sa_all.meta["n_v_probes"] == 5
    assert len(sa_all.air) == 8  # 7 TCR + 1 IGH probe hits

    sa_dom = io.from_gene_probes(xdir, loci=("TRA", "TRB"), dominant_only=True)
    assert set(sa_dom.air["locus"]) == {"TRA", "TRB"}
    # Cell 0 had TRAV1-2 (4) vs TRAV12-1 (1) -> keeps TRAV1-2; TRBV7-9 (6) vs TRBV20-1 (2) -> keeps TRBV7-9
    c0 = sa_dom.air[sa_dom.air["spot_id"] == "cell_0000-1"].set_index("locus")["v_call"].to_dict()
    assert c0 == {"TRA": "TRAV1-2", "TRB": "TRBV7-9"}


def test_sirup_airr_barcodes_and_sptcr_partial_missing_cdr3(tmp_path):
    # 1. SIRUP consensus AIRR (no cell_id; "<cluster>,<barcode>" in sequence_id + cc_bc_umi)
    bcs = ["AAACAAGTATCTCCCA-1", "AAACACCAATAACTGC-1", "AAACAGCTTTCAGAAG-1"]
    gex = ad.AnnData(
        X=sparse.csr_matrix(np.ones((3, 2), dtype=np.float32)),
        obs=pd.DataFrame({"in_tissue": [True, True, True]}, index=pd.Index(bcs, dtype=str)),
        var=pd.DataFrame(index=pd.Index(["IGHG1", "CD19"], dtype=str)),
    )
    gex.obsm["spatial"] = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]])
    gex.uns["spaclone_unit"] = {"um_per_unit": 1.0, "rule": "test um"}

    sirup_df = pd.DataFrame(
        {
            "sequence_id": ["9,AAACAAGTATCTCCCA", "3,AAACACCAATAACTGC"],
            "locus": ["IGH", "IGH"],
            "v_call": ["IGHV3-23*01", "IGHV1-69*01"],
            "j_call": ["IGHJ4*02", "IGHJ6*02"],
            "c_call": ["IGHG1", "IGHM"],
            "junction_aa": ["CARDRGMDVW", "CARGYYYYYMDVW"],
            "productive": ["T", "T"],
            "consensus_count": [3, 2],
            "cc_bc_umi": [3, 2],
            "n_productive_reads": [3, 2],
        }
    )
    sirup_p = tmp_path / "sirup_bcr.tsv"
    sirup_df.to_csv(sirup_p, sep="\t", index=False)
    sa_sirup = io.read(gex, sirup_p)
    assert len(sa_sirup.air) == 2
    assert set(sa_sirup.air["spot_id"]) == {"AAACAAGTATCTCCCA-1", "AAACACCAATAACTGC-1"}

    # 2. RAD / ONT raw AIRR with cell_barcode column (no cell_id)
    rad_df = sirup_df.drop(columns=["cc_bc_umi", "n_productive_reads"]).assign(
        sequence_id=["read1", "read2"], cell_barcode=["AAACAAGTATCTCCCA", "AAACACCAATAACTGC"]
    )
    rad_p = tmp_path / "rad_ont.tsv"
    rad_df.to_csv(rad_p, sep="\t", index=False)
    sa_rad = io.read(gex, rad_p)
    assert len(sa_rad.air) == 2

    # 3. SPTCR-seq with anchor-less CDR3_aa and partial missing rows
    sptcr_df = pd.DataFrame(
        {
            "index": ["TRB_0", "TRB_1", "TRB_2"],
            "barcode": bcs,
            "expression": [10, 5, 2],
            "Locus": ["TRB", "TRB", "TRB"],
            "V": ["TRBV7-9*01", "TRBV20-1*01", "TRBV5-1*01"],
            "D": ["TRBD1*01", None, None],
            "J": ["TRBJ2-1*01", "TRBJ2-7*01", "TRBJ1-1*01"],
            "CDR3": ["GCCAGCAGTTTACTA", "GCTAGTGATGGCTAC", None],
            "CDR3_aa": ["ASSLL", "ASDGY", None],
        }
    )
    sptcr_p = tmp_path / "sptcr.csv"
    sptcr_df.to_csv(sptcr_p, index=False)
    with pytest.warns(UserWarning, match="empty cdr3_aa"):
        sa_sp = io.read(gex, sptcr_p)
    assert len(sa_sp.air) == 2
    assert sa_sp.meta["n_records_dropped_no_clone"] == 1


def test_bcr_shm_keyerror_hints_available_alignment_columns():
    df_mixcr = pd.DataFrame({"v_call": ["IGHV1-1"], "c_call": ["IGHG1"], "v_alignment_mixcr": ["0|150|300|0|150||700"]})
    with pytest.raises(KeyError, match="mixcr_alignment='v_alignment_mixcr'"):
        bcr.shm(df_mixcr, min_reads=0)
    df_airr = pd.DataFrame(
        {
            "v_call": ["IGHV1-1"],
            "c_call": ["IGHG1"],
            "sequence_alignment": ["ACGT" * 40],
            "germline_alignment": ["ACGT" * 40],
        }
    )
    with pytest.raises(KeyError, match="sequence_alignment='sequence_alignment'"):
        bcr.shm(df_airr, min_reads=0)


def test_read_spatial_vdj_preserves_mixcr_alignments_and_provenance(tmp_path):
    bcs = [
        "AAACAAGTATCTCCCA-1",
        "AAACACCAATAACTGC-1",
        "AAACAGCTTTCAGAAG-1",
        "AAACAGGGTCTATATT-1",
        "AAACAGTGTTCCTGGG-1",
        "AAACATTTCCCGGATT-1",
    ]
    outs = _write_visium_raw_only(tmp_path / "sr_align", bcs)
    clones = pd.DataFrame(
        {
            "cloneId": [0, 1],
            "cloneCount": [10, 5],
            "allVHitsWithScore": ["IGHV3-23*00(1000)", "TRBV7-9*00(900)"],
            "allJHitsWithScore": ["IGHJ4*00(200)", "TRBJ2-1*00(200)"],
            "allCHitsWithScore": ["IGHG1*00(500)", "TRBC2*00(400)"],
            "allVAlignments": ["0|180|296|0|180|SA10GSA20T|850", "0|180|290|0|180||900"],
            "nSeqCDR3": ["TGTGCGAGAGATCGGGGCATGGACGTCTGG", "TGTGCCAGCAGTTTACTAGCGTTC"],
            "aaSeqCDR3": ["CARDRGMDVW", "CASSLLAF"],
        }
    )
    # Indexed DataFrame (index = barcodes) with duplicate alias clone column "0" and "clonotype0"
    mat = pd.DataFrame(
        {"0": [2, 1], "clonotype0": [3, 0], "1": [0, 4]},
        index=pd.Index(["AAACAAGTATCTCCCA-1", "AAACACCAATAACTGC-1"], name="st_barcode"),
    )
    sa = io.read_spatial_vdj(outs, clones, mat, count_type="umis", loci="IGH")
    assert "allVAlignments" in sa.air.columns
    assert sa.meta["reader"] == "read_spatial_vdj"
    assert sa.meta["level"] == "clone_spot" and sa.meta["molecule_level"] is False
    assert sa.air.attrs["spaclone"]["level"] == "clone_spot"
    assert sa.air.attrs["spaclone"]["reader"] == "read_spatial_vdj"
    assert sa.gex.uns["spaclone"]["level"] == "clone_spot"
    # Duplicate alias columns summed cleanly: 2 + 3 = 5 on spot 0, 1 on spot 1
    by_spot = sa.air.set_index("spot_id")["umi_count"].to_dict()
    assert by_spot == {"AAACAAGTATCTCCCA-1": 5.0, "AAACACCAATAACTGC-1": 1.0}
    # bcr.shm with min_reads="auto" works out-of-the-box on UMI-counted clone_spot data
    shm_out = bcr.shm(sa.air, mixcr_alignment="allVAlignments", baseline=None, min_aligned_nt=100)
    assert bool(shm_out["shm_evaluable"].all())
    assert list(shm_out["shm_mismatches"]) == [2, 2]
    # min_count <= 0 raises
    with pytest.raises(ValueError, match="min_count must be > 0"):
        io.read_spatial_vdj(None, clones, mat, min_count=0)


def test_bcr_shm_warning_reports_nan_reads_accurately():
    df = pd.DataFrame(
        {
            "v_call": ["IGHV1-1*01", "IGHV1-1*01"],
            "c_call": ["IGHG1", "IGHG1"],
            "v_alignment_mixcr": ["0|180|296|0|180|SA10G|850", "0|180|296|0|180||900"],
            "consensus_count": [np.nan, np.nan],
        }
    )
    with pytest.warns(bcr.SHMWarning, match="2 with missing/NaN read counts"):
        bcr.shm(df, mixcr_alignment="v_alignment_mixcr", baseline=None, min_reads=30, min_aligned_nt=100)


def test_airr_csv_and_sirup_guard_and_spaclone_run_without_junction(tmp_path):
    import spaclone

    bcs = ["AAACAAGTATCTCCCA-1", "AAACACCAATAACTGC-1", "AAACAGCTTTCAGAAG-1"]
    gex = ad.AnnData(
        X=sparse.csr_matrix(np.ones((3, 3), dtype=np.float32)),
        obs=pd.DataFrame({"in_tissue": [True, True, True]}, index=pd.Index(bcs, dtype=str)),
        var=pd.DataFrame(index=pd.Index(["TRAV1-2", "TRAV12-1", "CD3E"], dtype=str)),
    )
    gex.obsm["spatial"] = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]])
    gex.uns["spaclone_unit"] = {"um_per_unit": 1.0, "rule": "test um"}

    # 1. Comma-separated AIRR CSV reads cleanly without sep='\t' crash
    airr_csv = tmp_path / "airr_comma.csv"
    pd.DataFrame(
        {
            "sequence_id": ["s1", "s2"],
            "cell_id": bcs[:2],
            "locus": ["IGH", "IGH"],
            "v_call": ["IGHV3-23*01", "IGHV1-69*01"],
            "j_call": ["IGHJ4*02", "IGHJ6*02"],
            "junction_aa": ["CARDRGMDVW", "CARGYYYYYMDVW"],
            "productive": ["T", "T"],
            "consensus_count": [5, 4],
        }
    ).to_csv(airr_csv, index=False)
    sa_csv = io.read(gex, airr_csv)
    assert len(sa_csv.air) == 2

    # 2. Non-SIRUP AIRR with n_productive_reads & comma in sequence_id does NOT fabricate cell_id
    non_sirup = tmp_path / "non_sirup.tsv"
    pd.DataFrame(
        {
            "sequence_id": ["sampleA,ACGTTGCATGCA", "sampleB,TTGCAACGTACG"],
            "locus": ["IGH", "IGH"],
            "v_call": ["IGHV3-23*01", "IGHV1-69*01"],
            "j_call": ["IGHJ4*02", "IGHJ6*02"],
            "junction_aa": ["CARDRGMDVW", "CARGYYYYYMDVW"],
            "productive": ["T", "T"],
            "n_productive_reads": [4, 3],
        }
    ).to_csv(non_sirup, sep="\t", index=False)
    rec = io.read_receptors(non_sirup)
    assert "cell_id" not in rec.columns

    # 3. from_gene_probes: unsorted CSR tie-breaking deterministic, bare str loci works, duplicate obs_names raises
    X_unsorted = sparse.csr_matrix(
        (
            np.array([3.0, 3.0], dtype=np.float32),
            np.array([1, 0], dtype=np.int32),
            np.array([0, 2, 2, 2], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    assert not X_unsorted.has_sorted_indices
    gex_u = ad.AnnData(
        X=X_unsorted, obs=gex.obs.copy(), var=gex.var.copy(), obsm={"spatial": gex.obsm["spatial"].copy()}
    )
    gex_u.uns["spaclone_unit"] = {"um_per_unit": 1.0, "rule": "test um"}
    sa_u = io.from_gene_probes(gex_u, loci="TRA", dominant_only=True)
    assert list(sa_u.air["v_call"]) == ["TRAV1-2"]  # col 0 beats col 1 deterministically even on unsorted CSR

    gex_dup = ad.AnnData(
        X=np.ones((2, 2), dtype=np.float32),
        obs=pd.DataFrame(index=pd.Index(["c1", "c1"], dtype=str)),
        var=pd.DataFrame(index=pd.Index(["TRAV1-2", "CD3E"], dtype=str)),
        obsm={"spatial": np.array([[0.0, 0.0], [10.0, 0.0]])},
    )
    with pytest.raises(ValueError, match="obs_names are not unique"):
        io.from_gene_probes(gex_dup, unit_um=1.0)

    # 4. spaclone.run works without crashing on v_gene_probe (no junction_aa)
    sa_p = io.from_gene_probes(gex, dominant_only=True)
    rep = spaclone.run(sa_p, species="human", steps=("qc", "filter"), n_perm=19, rng=0)
    assert rep is not None


def test_read_spaceranger_all_false_in_tissue_and_xenium_dup_cells(tmp_path):
    # Raw-only Space Ranger with all string "0" in_tissue -> warns and returns 0 spots
    bcs = [
        "AAACAAGTATCTCCCA-1",
        "AAACACCAATAACTGC-1",
        "AAACAGCTTTCAGAAG-1",
        "AAACAGGGTCTATATT-1",
    ]
    outs = _write_visium_raw_only(tmp_path / "sr_empty", bcs)
    pos_p = outs / "spatial" / "tissue_positions_list.csv"
    df_pos = pd.read_csv(pos_p, header=None)
    df_pos[1] = "0"
    df_pos.to_csv(pos_p, header=False, index=False)
    with pytest.warns(UserWarning, match="0 spots have in_tissue == True"):
        a_empty = io.read_spaceranger(outs, matrix="filtered")
    assert a_empty.n_obs == 0

    # Xenium with duplicate cell_ids -> clear ValueError
    xen_dir = tmp_path / "xen_dup"
    xen_dir.mkdir()
    cells = [b"cell_0", b"cell_1"]
    X = sparse.csc_matrix(np.ones((2, 2), dtype=np.int32))
    with h5py.File(xen_dir / "GSM_cell_feature_matrix.h5", "w") as h:
        m = h.create_group("matrix")
        m.create_dataset("data", data=X.data)
        m.create_dataset("indices", data=X.indices)
        m.create_dataset("indptr", data=X.indptr)
        m.create_dataset("shape", data=np.array([2, 2], dtype=np.int64))
        m.create_dataset("barcodes", data=np.array(cells))
        f = m.create_group("features")
        f.create_dataset("id", data=np.array([b"G0", b"G1"]))
        f.create_dataset("name", data=np.array([b"CD3E", b"TRAV1-2"]))
        f.create_dataset("feature_type", data=np.array([b"Gene Expression", b"Gene Expression"]))
    tab = pd.DataFrame({"cell_id": ["cell_0", "cell_0"], "x_centroid": [1.0, 2.0], "y_centroid": [1.0, 2.0]})
    buf = _io.BytesIO()
    tab.to_parquet(buf, index=False)
    with gzip.open(xen_dir / "GSM_cells.parquet.gz", "wb") as fh:
        fh.write(buf.getvalue())
    with pytest.raises(ValueError, match="duplicate cell_id"):
        io.read_xenium(xen_dir)


def test_preprocess_long_read_audit_regressions():
    from spaclone import pp

    # 1. Full sequence_alignment/germline_alignment SNP discovery + consensus_level="none" without consensus_count
    germ = "CAGGTGCAGCTGGTGCAGTCTGGGGCTGAGGTGAAGAAGCCTGGGTCCTCGGTGAAGGTCTCCTGCAAGGCTTCTGGAGGCACCTTCAGCAGCTATGCTATCAGCTGGGTGCGACAGGCCCCTGGACAAGGGCTTGAGTGGATGGGAGGGATCATCCCTATCTTTGGTACAGCAAACTACGCACAGAAGTTCCAGGGCAGAGTCACGATTACCGCGGACGAATCCACGAGCACAGCCTACATGGAGCTGAGCAGCCTGAGATCTGAGGACACGGCCGTGTATTACTGTGCGAGA"
    seq_snp = germ[:40] + ("A" if germ[40] != "A" else "G") + germ[41:]
    aa_valid = "ACDEFGHIKLMNPQRSTVWY"
    rows = [
        {
            "cell_id": f"SPOT_{i}",
            "umi": f"UMI_{i}",
            "locus": "TRB",
            "v_call": "TRBV7-9*01",
            "j_call": "TRBJ2-1*01",
            "junction_aa": f"CASSL{aa_valid[i]}G{aa_valid[(i * 3) % 20]}F",
            "productive": True,
            "sequence_alignment": seq_snp,
            "germline_alignment": germ,
        }
        for i in range(8)
    ]
    df_no_reads = pd.DataFrame(rows)
    res_none = pp.preprocess_long_read(df_no_reads, technology="r2c2", consensus_level="none", snp_min_clones=5)
    assert len(res_none.snps) == 1
    assert int(res_none.air["lr_snps_masked"].sum()) == 8

    # 2. cell_id automatic fallback + technology="auto" with spot_key="cell_id" detects "ont"
    ont_rows = []
    for i in range(4):
        for _r in range(4):
            ont_rows.append(
                {
                    "cell_id": f"BC_{i}",
                    "umi": "AAAA1111",
                    "locus": "IGH",
                    "v_call": "IGHV3-23*01",
                    "j_call": "IGHJ4*01",
                    "junction_aa": "CARDRGMDVW",
                    "productive": True,
                    "sequence_alignment": germ,
                    "germline_alignment": germ,
                }
            )
    df_ont = pd.DataFrame(ont_rows)
    res_auto = pp.preprocess_long_read(df_ont, technology="auto", mask_snps=False)
    assert res_auto.params["technology_used"] == "ont"
    assert res_auto.params["consensus_level"] == "two_stage"
    assert len(res_auto.air) == 4
