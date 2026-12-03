"""Comprehensive tests for long-read spatial BCR/TCR preprocessing, SHM denoising and MiXCR lineage trees."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from spaclone import bcr, io, pp, validate_air

DATA = Path(__file__).resolve().parent / "_data"
CT = DATA / "airspace_mini_ovp_clone_table.txt"


def _beads():
    g = np.arange(6) * 10.0
    xx, yy = np.meshgrid(g, g)
    bc = [f"BEAD{i:03d}" for i in range(36)] + ["BEAD098", "BEAD099"]
    x, y = np.r_[xx.ravel(), 25.0, 5000.0], np.r_[yy.ravel(), 25.0, 5000.0]
    counts = np.full((38, 3), 50.0, np.float32)
    counts[36] = 10
    obs = pd.DataFrame({"barcode": bc, "x": x, "y": y}, index=bc)
    return ad.AnnData(X=sp.csc_matrix(counts), obs=obs, var=pd.DataFrame(index=["Igkc", "Ighm", "Actb"]))


def test_parse_c3poa_header():
    headers = [
        ">0b549ffe-eb52_27.6_9338_94_1280_1029_13_119_0.965_racon|30137",
        ">bfc71360-5594_27.3_3032_0_1810_1557|223398.1",
        ">abcd_29.1_4000_3_1200_950_medaka|1",
        "not_a_c3poa_header",
        None,
    ]
    df = pp.parse_c3poa_header(headers)
    assert df["lr_subread_count"].iloc[:3].tolist() == [94.0, 0.0, 3.0]
    assert df["lr_read_qual"].iloc[:2].tolist() == pytest.approx([27.6, 27.3])
    assert df["lr_is_polished"].tolist() == [True, False, True, False, False]
    assert np.isnan(df["lr_subread_count"].iloc[3]) and np.isnan(df["lr_subread_count"].iloc[4])


def test_long_read_qc_mixcr_and_airr():
    # MiXCR table: row 0 clean, row 1 has V indel + FR1 frameshift + C error + 0 subreads, row 2 has chimera burst
    mixcr_df = pd.DataFrame(
        {
            "spot_id": ["S1", "S2", "S3"],
            "x_um": [0.0, 10.0, 20.0],
            "y_um": [0.0, 0.0, 0.0],
            "locus": ["IGH", "IGH", "IGH"],
            "clone_id": ["c1", "c1", "c2"],
            "junction_aa": ["CARIATYYGNYDYW", "CARIATYYGNYDYW", "CARDYGGFAYW"],
            "productive": [True, True, True],
            "v_call": ["IGHV8-8*00", "IGHV8-8*00", "IGHV1-1*00"],
            "v_alignment_mixcr": [
                "100|300|398|0|200|SA150G|1900.0",
                "10|310|398|0|300|DC50I100TI100TI100CSA200G|2500.0",
                "100|300|398|0|200|SA120GSC121TSG122AST123CSA125GSC127T|1500.0",
            ],
            "j_alignment_mixcr": ["0|40|50|200|240||400.0"] * 3,
            "c_alignment_mixcr": [
                "0|100|100|240|340||500.0",
                "0|100|100|340|440|SA10GSC20TDA30I40GSA50G|300.0",
                "0|100|100|240|340||500.0",
            ],
            "aaSeqFR1": ["region_not_covered", "QVTLKESGPGIL_ALPDPQSDLFFL", "region_not_covered"],
            "descrsR1": [
                ">u1_28.5_5000_12_1200_900_racon|1",
                ">u2_25.0_2000_0_1500_1200|2",
                ">u3_28.0_4000_4_1200_900|3",
            ],
            "vdj_sequence": ["ACGT" * 60, "ACGT" * 60, "ACGT" * 50 + "NNNN"],
        }
    )
    qc = pp.long_read_qc(mixcr_df)
    assert qc["lr_v_aligned_nt"].tolist() == [200, 299, 200]
    assert qc["lr_v_indels"].tolist() == [0, 4, 0]
    assert qc["lr_v_max_indel"].tolist() == [0, 3, 0]
    assert qc["lr_full_productive"].tolist() == [True, False, True]
    assert qc["lr_chimera"].tolist() == [False, False, True]
    assert qc["lr_c_error_rate"].iloc[0] == 0.0 and qc["lr_c_error_rate"].iloc[1] == pytest.approx(0.05)
    assert qc["lr_subread_count"].tolist() == [12.0, 0.0, 4.0]
    assert qc["lr_is_polished"].tolist() == [True, False, False]
    assert qc["lr_non_N_prop"].iloc[0] == pytest.approx(1.0) and qc["lr_non_N_prop"].iloc[2] < 1.0

    # AIRR / IgBLAST table parity with SIRUP::addSequenceQualityMetrics
    airr_df = pd.DataFrame(
        {
            "spot_id": ["S1", "S2"],
            "x_um": [0.0, 10.0],
            "y_um": [0.0, 0.0],
            "locus": ["IGH", "TRB"],
            "clone_id": ["c1", "c2"],
            "junction_aa": ["CARDYW", "CASSLGYEQYF"],
            "productive": [True, True],
            "sequence": ["ACGTACGTACGT", "ACGTNNACGTAC"],
            "sequence_alignment": ["...ACGT---ACGT", "......ACGT----ACGT"],
            "v_sequence_alignment": ["ACGTACGTACGT", "ACGT--GTACGT"],
            "v_germline_alignment": ["ACGTACGTACGA", "ACGTACGTACGT"],
            "j_sequence_alignment": ["ACGTACGTACGT", "ACGTACGTACGT"],
        }
    )
    aqc = pp.long_read_qc(airr_df)
    assert aqc["lr_opening_gap_length"].tolist() == [3, 6]
    assert aqc["lr_max_gap_length"].tolist() == [3, 6]
    assert aqc["lr_v_indels"].tolist() == [0, 2]
    assert aqc["lr_v_max_indel"].tolist() == [0, 2]
    assert aqc["lr_v_substitutions"].tolist() == [1, 0]
    assert aqc["lr_j_aligned_nt"].tolist() == [12, 12]
    assert aqc["lr_non_N_prop"].iloc[0] == pytest.approx(1.0) and aqc["lr_non_N_prop"].iloc[1] == pytest.approx(10 / 12)


def test_umi_collision_splitting_and_quality_ranked_consensus():
    """Within one (spot, umi, locus):
    - Two reads of Clone A (one clean, one with an indel + private error) + one read of Clone A (clean, shared sub)
      merge into ONE consensus molecule with consensus_count=3, indel-free, keeping ONLY the shared substitution!
    - A 4th read with the SAME 7-nt UMI from a DIFFERENT V/J clone (Clone B) is split into its own molecule!
    """
    seq_a = "ACGT" * 50 + "TGTGCTCGAGACTACTGG"
    seq_a_err = "ACGT" * 49 + "ACTT" + "TGTGCTCGAGACTACTGG"  # 1-nt diff (>99% identity)
    seq_b = "TGCA" * 50 + "TGTGCGAGGGGCTTTTGG"  # completely different clone colliding on same UMI
    df = pd.DataFrame(
        {
            "spot_id": ["B1"] * 4,
            "x_um": [0.0] * 4,
            "y_um": [0.0] * 4,
            "umi": ["AAAAAAA"] * 4,
            "locus": ["IGH"] * 4,
            "clone_id": ["A", "A", "A", "B"],
            "v_call": ["IGHV1-1*00", "IGHV1-1*00", "IGHV1-1*00", "IGHV8-8*00"],
            "j_call": ["IGHJ2*00", "IGHJ2*00", "IGHJ2*00", "IGHJ4*00"],
            "c_call": ["IGHG1"] * 4,
            "junction_aa": ["CARDYW", "CARDYW", "CARDYW", "CARGFW"],
            "junction": ["TGTGCTCGAGACTACTGG"] * 3 + ["TGTGCGAGGGGCTTTTGG"],
            "productive": [True] * 4,
            "consensus_count": [1.0] * 4,
            "v_alignment_mixcr": [
                # Row 0: corrupted read first in file order (indel + private false sub SG180A + FR1 frameshift)
                "100|300|390|0|200|DC110SA150GSG180A|1500.0",
                # Row 1: clean read with shared SA150G + private ST200C
                "100|300|390|0|200|SA150GST200C|1900.0",
                # Row 2: clean read with shared SA150G only
                "100|300|390|0|200|SA150G|1950.0",
                # Row 3: distinct clone colliding on UMI AAAAAAA
                "100|300|390|0|200||2000.0",
            ],
            "j_alignment_mixcr": ["0|40|50|200|240||400.0"] * 4,
            "aaSeqFR1": ["QVTL_BAD", "region_not_covered", "region_not_covered", "region_not_covered"],
            "vdj_sequence": [seq_a_err, seq_a, seq_a, seq_b],
        }
    )
    cons = pp.consensus_long_reads(
        df, level="umi", umi_identity=0.95, min_consensus_count=1, polish_same_clone_spot=False
    )
    # 2 distinct molecules: Clone A (3 reads total, 2 productive) and Clone B (1 read)
    assert len(cons) == 2
    a = cons[cons["clone_id"] == "A"].iloc[0]
    b = cons[cons["clone_id"] == "B"].iloc[0]
    assert a["consensus_count"] == 3.0 and a["n_productive_reads"] == 2.0
    assert a["lr_v_indels"] == 0 and a["lr_full_productive"]
    # Shared SA150G (2/2 = 100%) kept; private ST200C (1/2 = 50% < 0.51) & indel-read SG180A removed!
    assert (
        a["lr_v_substitutions"] == 1 and "SA150G" in a["v_alignment_mixcr"] and "ST200C" not in a["v_alignment_mixcr"]
    )
    assert b["consensus_count"] == 1.0 and b["v_call"] == "IGHV8-8*00"


def test_two_stage_sirup_consensus_and_top_per_spot():
    """Two-stage UMI + spot consensus (SIRUP mode) merges two single-read UMIs of the same sequence on a spot."""
    seq = "ACGT" * 45 + "TGTGCTCGAGACTACTGG"
    df = pd.DataFrame(
        {
            "spot_id": ["B1", "B1", "B1"],
            "x_um": [0.0, 0.0, 0.0],
            "y_um": [0.0, 0.0, 0.0],
            "umi": ["UMI1", "UMI2", "UMI3"],
            "locus": ["IGH", "IGH", "IGH"],
            "clone_id": ["A", "A", "B"],
            "v_call": ["IGHV1-1*00", "IGHV1-1*00", "IGHV2-2*00"],
            "j_call": ["IGHJ2*00", "IGHJ2*00", "IGHJ4*00"],
            "junction_aa": ["CARDYW", "CARDYW", "CARGFW"],
            "junction": ["TGTGCTCGAGACTACTGG", "TGTGCTCGAGACTACTGG", "TGTGCGAGGGGCTTTTGG"],
            "productive": [True, True, True],
            "consensus_count": [1.0, 1.0, 1.0],
            "v_alignment_mixcr": [
                "100|300|390|0|200|SA150G|1900.0",
                "100|300|390|0|200|SA150GST210C|1890.0",
                "100|300|390|0|200||2000.0",
            ],
            "j_alignment_mixcr": ["0|40|50|200|240||400.0"] * 3,
            "vdj_sequence": [seq, seq, "TGCA" * 45 + "TGTGCGAGGGGCTTTTGG"],
        }
    )
    res = pp.consensus_long_reads(df, level="two_stage", min_consensus_count=2, top_per_spot=True)
    # Only Clone A reaches consensus_count=2; singleton Clone B is filtered out
    assert len(res) == 1
    assert res.iloc[0]["clone_id"] == "A"
    assert res.iloc[0]["consensus_count"] == 2.0
    assert res.iloc[0]["lr_v_substitutions"] == 1  # SA150G kept, 1/2 ST210C dropped
    assert res.iloc[0]["prop_total_consensus"] == pytest.approx(1.0)


def test_coverage_aware_germline_snp_discovery_before_chimera_filter():
    """A 6-SNP strain polymorphism in 10 nt across 6 independent TRB clones is masked BEFORE chimera flagging,
    so legitimate strain-polymorphic reads are NOT falsely discarded as chimeras!"""
    rows = []
    codons = ["GCT", "TGT", "GAT", "GAA", "TTT", "GGT", "CAT", "ATT", "AAA", "CTG", "ATG", "AAT"]
    aas = "ACDEFGHIKLMN"
    # 6 independent TRB clones of TRBV1 carrying 6 strain SNPs at positions 10..18 (within 9 nt!)
    strain_muts = "SA10GSC12TSG13AST15CSA17GSC18T"
    for i in range(6):
        rows.append(
            {
                "spot_id": f"S{i}",
                "x_um": float(i * 20),
                "y_um": 0.0,
                "umi": f"UMI{i:04d}",
                "locus": "TRB",
                "clone_id": f"T{i}",
                "v_call": "TRBV1*00",
                "j_call": f"TRBJ1-{(i % 4) + 1}*00",
                "c_call": "TRBC1",
                "junction_aa": f"CASS{aas[i]}{aas[(i + 3) % 12]}{aas[(i + 6) % 12]}{aas[(i + 9) % 12]}QYF",
                "junction": (
                    f"TGTGCCAGCAGC{codons[i]}{codons[(i + 3) % 12]}{codons[(i + 6) % 12]}"
                    f"{codons[(i + 9) % 12]}CAGTACTTC"
                ),
                "productive": True,
                "consensus_count": 1.0,
                "v_alignment_mixcr": f"0|200|300|0|200|{strain_muts}|1800.0",
                "j_alignment_mixcr": "0|40|50|200|240||400.0",
            }
        )
    # Plus 6 5'-truncated clones of TRBV1 starting at pos 100 (should NOT dilute pos 10..18 denominator!)
    for i in range(6, 12):
        rows.append(
            {
                "spot_id": f"S{i}",
                "x_um": float(i * 20),
                "y_um": 0.0,
                "umi": f"UMI{i:04d}",
                "locus": "TRB",
                "clone_id": f"T{i}",
                "v_call": "TRBV1*00",
                "j_call": f"TRBJ1-{(i % 4) + 1}*00",
                "c_call": "TRBC1",
                "junction_aa": f"CASS{aas[i]}{aas[(i + 3) % 12]}{aas[(i + 6) % 12]}{aas[(i + 9) % 12]}QYF",
                "junction": (
                    f"TGTGCCAGCAGC{codons[i]}{codons[(i + 3) % 12]}{codons[(i + 6) % 12]}"
                    f"{codons[(i + 9) % 12]}CAGTACTTC"
                ),
                "productive": True,
                "consensus_count": 1.0,
                "v_alignment_mixcr": "100|250|300|0|150||1500.0",
                "j_alignment_mixcr": "0|40|50|150|190||400.0",
            }
        )
    # Plus 1 genuine PCR chimera (unique clone with 6 random subs in 9 nt at pos 120..128)
    rows.append(
        {
            "spot_id": "S99",
            "x_um": 500.0,
            "y_um": 0.0,
            "umi": "UMICHIM",
            "locus": "IGH",
            "clone_id": "CHIM1",
            "v_call": "IGHV1-1*00",
            "j_call": "IGHJ2*00",
            "c_call": "IGHG1",
            "junction_aa": "CARAAAADYW",
            "junction": "TGTGCTCGAGCTGCAGCAGCTGACTACTGG",
            "productive": True,
            "consensus_count": 1.0,
            "v_alignment_mixcr": "100|300|390|0|200|SA120GSC121TSG123AST124CSA126GSC128T|1400.0",
            "j_alignment_mixcr": "0|40|50|200|240||400.0",
        }
    )
    df = pd.DataFrame(rows)

    snps = pp.discover_germline_snps(df, min_covering_clones=5, min_freq=0.50)
    # Coverage-aware denominator = 6 (NOT 12!), so all 6 SNPs have freq = 6/6 = 1.0
    assert len(snps) == 6
    assert (snps["clones_covering"] == 6).all() and np.allclose(snps["freq"], 1.0)

    # Run full preprocess_long_read: all 12 TRBV1 clones survive with 0 subs; CHIM1 is removed!
    res = pp.preprocess_long_read(df, technology="r2c2", min_subreads=0, filter_to="clone")
    assert len(res.snps) == 6
    assert len(res.air) == 12
    assert (res.air["lr_v_substitutions"] == 0).all()
    assert "CHIM1" not in set(res.air["clone_id"])


def test_collapse_neighbor_bleedover():
    df = pd.DataFrame(
        {
            "spot_id": ["S1", "S2", "S3", "S4"],
            "x_um": [0.0, 5.0, 10.0, 200.0],
            "y_um": [0.0, 0.0, 0.0, 0.0],
            "locus": ["IGH"] * 4,
            "clone_id": ["C1"] * 4,
            "sequence": ["ACGTACGT"] * 4,
            "consensus_count": [2.0, 10.0, 3.0, 4.0],
        }
    )
    col = pp.collapse_neighbor_bleedover(df, radius_um=8.0)
    # S1-S2-S3 form one connected component -> S2 (cc=10) wins; S4 at x=200 stays separate
    assert set(col["spot_id"]) == {"S2", "S4"}
    assert col.set_index("spot_id").loc["S2", "n_collapsed_neighbors"] == 3
    assert col.set_index("spot_id").loc["S4", "n_collapsed_neighbors"] == 1


def test_read_airspace_long_read_qc_and_best_representative(tmp_path):
    M = pd.read_csv(CT, sep="\t", dtype=str, keep_default_na=False)
    # Give BEAD000 / AAAAAAA / IGK (3 reads, 2 of clone 10) a corrupted first clone-10 read and a clean second clone-10 read
    M["allVAlignments"] = "100|260|390|0|160||1600.0"
    M["allJAlignments"] = "0|40|50|160|200||400.0"
    M["descrsR1"] = ">u_28.0_4000_5_1000_800_racon|1"
    M["aaSeqFR1"] = "QVQLQQSGAELV"
    M["nSeqFR3"] = "TACTATAACCCAGCCCTGAAG"
    M["best_edit_distance"] = "[0]"
    idx_10 = M[(M.barcode == "BEAD000") & (M.umi == "AAAAAAA") & (M.cloneId == "10")].index.tolist()
    assert len(idx_10) == 2
    M.loc[idx_10[0], "allVAlignments"] = "100|260|390|0|160|DC120SA150G|1400.0"
    M.loc[idx_10[0], "aaSeqFR1"] = "QVQL_BROKEN"
    M.loc[idx_10[0], "descrsR1"] = ">u_22.0_2000_0_1000_800|1"
    path = tmp_path / "lr_ovp_clone_table.txt"
    M.to_csv(path, sep="\t", index=False)

    # Default modal picks first clone-10 read (backward compatible!)
    sa_modal = io.read_airspace(_beads(), path, long_read_qc=True, representative="modal")
    m_modal = sa_modal.air.set_index(["spot_id", "umi", "locus"]).loc[("BEAD000", "AAAAAAA", "IGK")]
    assert not bool(m_modal["full_vdj_productive"]) and m_modal["r2c2_repeats"] == 0.0

    # representative="best" picks the clean racon-polished indel-free read!
    sa_best = io.read_airspace(_beads(), path, long_read_qc=True, representative="best")
    validate_air(sa_best.air)
    m_best = sa_best.air.set_index(["spot_id", "umi", "locus"]).loc[("BEAD000", "AAAAAAA", "IGK")]
    assert bool(m_best["full_vdj_productive"]) and m_best["r2c2_repeats"] == 5.0 and bool(m_best["is_racon"])
    assert "vdj_sequence" in sa_best.air.columns and "barcode_edit_distance" in sa_best.air.columns


def test_bcr_shm_long_read_options():
    air = pd.DataFrame(
        {
            "v_call": ["IGHV1-1*00"] * 4,
            "c_call": ["IGHG1"] * 4,
            "locus": ["IGH"] * 4,
            "consensus_count": [1.0] * 4,
            "v_alignment_mixcr": [
                "100|300|390|0|200|SA150GSC160TSG170A|1800.0",  # 3 clean subs (1 is germline SNP SA150G -> 2 subs)
                "100|300|390|0|200|DC120SA150GSC160TSG170A|1700.0",  # 1 indel -> excluded by max_indels=0
                "100|300|390|0|200|SA120GSC121TSG122AST123CSA125GSC127T|1400.0",  # chimera -> excluded
                "100|300|390|0|200|SA160GSC180TSG200AST220C|1800.0",  # 4 genuine subs -> mutated
            ],
        }
    )
    res = bcr.shm(
        air,
        mixcr_alignment="v_alignment_mixcr",
        baseline=None,
        min_reads=1,
        min_aligned_nt=100,
        max_indels=0,
        germline_snps={("IGHV1-1", 150, "G")},
        chimera_window=(6, 10),
    )
    assert res["shm_mismatches"].tolist() == [2, 2, 6, 4]
    assert res["shm_evaluable"].tolist() == [True, False, False, True]
    assert res["shm_mutated"].tolist() == [False, False, False, True]
    assert res["shm_indels"].tolist() == [0, 1, 0, 0]
    assert res["shm_chimera"].tolist() == [False, False, True, False]


def test_build_longread_trees_from_mixcr():
    """Direct germline-rooted parsimony trees from 5'-truncated MiXCR long reads (with 2-spot noise scrubbing)."""
    rows = []
    # Clone C1: trunk mutation SA200G (in all 6 spots), branch 1 SC240T (in 3 spots), branch 2 SG260A (in 2 spots)
    # Plus 1 private single-spot error ST280C (reverted by noise_min_spots=2) and 1 indel read (excluded)
    specs = [
        ("S1", 0.0, 0.0, "IgG", "150|320|390|0|170|SA200GSC240T|1600.0"),
        ("S2", 10.0, 0.0, "IgG", "100|320|390|0|220|SA200GSC240T|2100.0"),
        ("S3", 20.0, 0.0, "IgG", "150|320|390|0|170|SA200GSC240TST280C|1590.0"),
        ("S4", 30.0, 0.0, "IgG", "120|320|390|0|200|SA200GSG260A|1900.0"),
        ("S5", 40.0, 0.0, "IgG", "160|320|390|0|160|SA200GSG260A|1500.0"),
        ("S6", 50.0, 0.0, "IgM", "100|320|390|0|220|SA200G|2150.0"),
        ("S7", 60.0, 0.0, "IgG", "100|320|390|0|220|DC140SA200G|1900.0"),  # indel read -> excluded
    ]
    for sp_id, x, y, iso, aln in specs:
        rows.append(
            {
                "spot_id": sp_id,
                "x_um": x,
                "y_um": y,
                "locus": "IGH",
                "clone_id": "CLONE1",
                "v_call": "IGHV1-1*00",
                "j_call": "IGHJ2*00",
                "isotype": iso,
                "consensus_count": 1.0,
                "v_alignment_mixcr": aln,
            }
        )
    df = pd.DataFrame(rows)
    trees = bcr.build_longread_trees(
        df,
        traits=("isotype",),
        min_aligned_nt=100,
        max_indels=0,
        noise_min_spots=2,
        min_tips=3,
        rng=0,
    )
    assert "CLONE1" in trees
    tree = trees["CLONE1"]
    assert tree.score == pytest.approx(3.0)  # exactly 3 shared mutations: SA200G, SC240T, SG260A!
    tt = bcr.tip_table(trees)
    assert len(tt) == 6  # S7 excluded due to indel; S3's singleton error ST280C reverted cleanly
    assert tt["mutations"].max() == 2
    assert tt["depth"].max() == pytest.approx(2.0)


def test_airr_5prime_truncated_germline_snp_discovery_and_masking():
    """AIRR alignments with leading 5'-truncation dots keep exact germline span for SNP discovery and masking."""
    germ = "ACGT" * 40  # 160 nt
    # SNP at pos 2 (G -> A) present in 6 full-length clones; 6 more clones truncated at first 40 nt
    q_full = "ACAT" + germ[4:]
    q_trunc = "." * 40 + germ[40:]
    aas = "ACDEFGHIKLMN"
    rows = []
    for i in range(12):
        rows.append(
            {
                "spot_id": f"S{i}",
                "x_um": float(i * 10),
                "y_um": 0.0,
                "umi": f"U{i:03d}",
                "locus": "TRB",
                "clone_id": f"C{i}",
                "v_call": "TRBV2*01",
                "j_call": f"TRBJ1-{(i % 4) + 1}*01",
                "junction_aa": f"CASS{aas[i]}{aas[(i + 3) % 12]}{aas[(i + 6) % 12]}{aas[(i + 9) % 12]}QYF",
                "productive": True,
                "v_sequence_alignment": q_full if i < 6 else q_trunc,
                "v_germline_alignment": germ,
                "j_sequence_alignment": "ACGT" * 8,
            }
        )
    df = pd.DataFrame(rows)
    snps = pp.discover_germline_snps(df, min_covering_clones=5, min_freq=0.50, min_v_aligned_nt=100)
    assert len(snps) == 1
    assert snps.iloc[0]["pos"] == 2 and snps.iloc[0]["alt"] == "A"
    assert snps.iloc[0]["clones_covering"] == 6 and snps.iloc[0]["freq"] == pytest.approx(1.0)
    masked = pp.mask_germline_snps(df, snps)
    assert masked["lr_snps_masked"].tolist() == [1] * 6 + [0] * 6
    qc = pp.long_read_qc(masked)
    assert (qc["lr_v_substitutions"] == 0).all()


def test_preprocess_long_read_spatial_air_presets_and_tcr_indel_rescue():
    """SpatialAIR round-trip preserves gex + meta; TCR V-indel rescue works as specified."""
    sa = io.read_airspace(_beads(), CT, collapse=None, long_read_qc=True)
    sa.air["v_alignment_mixcr"] = "100|260|390|0|160||1600.0"
    sa.air["j_alignment_mixcr"] = "0|40|50|160|200||400.0"
    sa.meta["custom_tag"] = "pnas_test"
    res = pp.preprocess_long_read(sa, technology="r2c2", min_subreads=0, mask_snps=False)
    sa_out = res.to_spatial_air()
    assert sa_out.gex is sa.gex
    assert sa_out.meta["custom_tag"] == "pnas_test"
    assert "long_read" in sa_out.meta

    # TCR with V-region indel + valid CDR3 is rescued in lr_pass_clone when rescue_tcr_v_indels=True,
    # while remaining excluded from lr_pass_shm (indel-free SHM gate).
    tcr_df = pd.DataFrame(
        {
            "spot_id": ["S1"],
            "x_um": [0.0],
            "y_um": [0.0],
            "umi": ["U1"],
            "locus": ["TRB"],
            "clone_id": ["T1"],
            "v_call": ["TRBV1*00"],
            "j_call": ["TRBJ1-1*00"],
            "junction_aa": ["CASSLGYEQYF"],
            "productive": [True],
            "aaSeqFR1": ["QVTL_FS"],
            "v_alignment_mixcr": ["100|260|390|0|160|DC120|1400.0"],
            "j_alignment_mixcr": ["0|40|50|160|200||400.0"],
        }
    )
    r_yes = pp.preprocess_long_read(
        tcr_df, technology="r2c2", min_subreads=0, mask_snps=False, rescue_tcr_v_indels=True, filter_to="none"
    )
    assert bool(r_yes.air.iloc[0]["lr_pass_clone"]) and not bool(r_yes.air.iloc[0]["lr_pass_shm"])
    r_no = pp.preprocess_long_read(
        tcr_df, technology="r2c2", min_subreads=0, mask_snps=False, rescue_tcr_v_indels=False, filter_to="none"
    )
    assert len(r_no.air) == 0  # dropped at consensus productive gate when not rescued


def test_long_read_qc_sequence_alignment_only_airr():
    """C1 regression: sequence_alignment-only AIRR tables parse cleanly including j_sequence_alignment."""
    germ = "ACGT" * 40
    df = pd.DataFrame(
        {
            "spot_id": ["S1", "S2"],
            "x_um": [0.0, 10.0],
            "y_um": [0.0, 0.0],
            "umi": ["U1", "U2"],
            "locus": ["IGH", "IGH"],
            "clone_id": ["C1", "C2"],
            "v_call": ["IGHV1-1*01", "IGHV1-1*01"],
            "j_call": ["IGHJ1*01", "IGHJ1*01"],
            "junction_aa": ["CARDYYYFDYW", "CARGYYYFDYW"],
            "productive": [True, True],
            "sequence_alignment": [germ, "ACAT" + germ[4:]],
            "germline_alignment": [germ, germ],
            "j_sequence_alignment": ["ACGT" * 6, "ACGT" * 6],
        }
    )
    qc = pp.long_read_qc(df)
    assert qc["lr_v_aligned_nt"].tolist() == [160, 160]
    assert qc["lr_v_substitutions"].tolist() == [0, 1]
    assert qc["lr_j_aligned_nt"].tolist() == [24, 24]
    res = pp.preprocess_long_read(df, technology="r2c2", min_subreads=0, mask_snps=False)
    assert len(res.air) == 2 and bool(res.air["lr_pass_shm"].all())


def test_ont_spot_consensus_works_with_bcr_shm_auto_floor():
    """C2 regression: technology='ont' sets level='spot_consensus', recognized as one-unit by bcr.shm(min_reads='auto')."""
    base_seq = "ACGT" * 45
    rows = []
    for i in range(4):
        rows.append(
            {
                "spot_id": "S1",
                "x_um": 0.0,
                "y_um": 0.0,
                "umi": f"U{i % 2}",
                "locus": "IGH",
                "clone_id": "C1",
                "v_call": "IGHV1-1*00",
                "j_call": "IGHJ1*00",
                "c_call": "IGHG1*00",
                "junction_aa": "CARDYYYFDYW",
                "junction": "TGTGCGAGAGATTACTACTACTTTGACTACTGG",
                "productive": True,
                "vdj_sequence": base_seq,
                "v_alignment_mixcr": "100|260|390|0|160|SA110GSC140T|1500.0",
                "j_alignment_mixcr": "0|40|50|160|200||400.0",
            }
        )
    res = pp.preprocess_long_read(pd.DataFrame(rows), technology="ont", mask_snps=False)
    assert res.air.attrs["spaclone"]["level"] == "spot_consensus"
    out = bcr.shm(res.air, mixcr_alignment="v_alignment_mixcr", baseline=None, min_aligned_nt=100)
    assert int(out["shm_evaluable"].sum()) == 1
    assert int(out.iloc[0]["shm_mismatches"]) == 2


def test_airr_consensus_polishing_and_indel_overhang_clustering():
    """C4 regression: AIRR alignments are polished in both UMI & spot stages, and 1-bp indel / 3' overhangs cluster."""
    germ = "ACGT" * 50  # 200 nt
    err1 = "ACAT" + germ[4:]  # error at pos 2
    # 1-bp deletion at pos 170 and 5-nt shorter 3' overhang still cluster with clean reads
    s_clean = germ + "TGTGCGAGAGATTACTACTACTTTGACTACTGG"
    s_err = err1 + "TGTGCGAGAGATTACTACTACTTTGACTACTGG"
    s_del = s_clean[:170] + s_clean[171:]
    s_overhang = s_clean[:-5]
    assert pp.longread._overlap_identity(s_clean, s_del) > 0.99
    assert pp.longread._overlap_identity(s_clean, s_overhang) > 0.99

    df = pd.DataFrame(
        {
            "spot_id": ["S1", "S1", "S1", "S1", "S1"],
            "x_um": [0.0] * 5,
            "y_um": [0.0] * 5,
            "umi": ["U1", "U1", "U1", "U1", "U2"],
            "locus": ["IGH"] * 5,
            "clone_id": ["C1"] * 5,
            "v_call": ["IGHV1-1*01"] * 5,
            "j_call": ["IGHJ1*01"] * 5,
            "junction_aa": ["CARDYYYFDYW"] * 5,
            "junction": ["TGTGCGAGAGATTACTACTACTTTGACTACTGG"] * 5,
            "productive": [True] * 5,
            "sequence": [s_err, s_clean, s_clean, s_overhang, s_err],
            "v_sequence_alignment": [err1, germ, germ, germ, err1],
            "v_germline_alignment": [germ] * 5,
            "j_sequence_alignment": ["ACGT" * 8] * 5,
        }
    )
    cons = pp.consensus_long_reads(df, level="umi", polish_same_clone_spot=True)
    assert len(cons) == 2  # U1 (4 reads incl. 3' overhang) and U2 (1 read, spot-polished against U1)
    assert sorted(cons["consensus_count"].tolist()) == [1.0, 4.0]
    # Both U1 (via UMI voting) and U2 (via same-clone spot polishing) revert the error at pos 2 to germline!
    assert (cons["lr_v_substitutions"] == 0).all()
    assert "N" not in cons.iloc[0]["sequence"]


def test_custom_chimera_imgt_offset_expanded_clone_and_shm_trim():
    """M1/M2/M3/M4/C3 regressions: custom chimera, IMGT g_start offset, expanded clone, bcr.shm trim, lineage traits."""
    # M1: custom chimera threshold preserved even with mask_snps=False
    df_ch = pd.DataFrame(
        {
            "spot_id": ["S1"],
            "x_um": [0.0],
            "y_um": [0.0],
            "umi": ["U1"],
            "locus": ["IGH"],
            "clone_id": ["C1"],
            "v_call": ["IGHV1-1*00"],
            "j_call": ["IGHJ1*00"],
            "junction_aa": ["CARDYYYFDYW"],
            "productive": [True],
            "v_alignment_mixcr": ["100|260|390|0|160|SA150GSC151TSG152AST153C|1400.0"],
            "j_alignment_mixcr": ["0|40|50|160|200||400.0"],
        }
    )
    r_ch = pp.preprocess_long_read(
        df_ch,
        technology="r2c2",
        min_subreads=0,
        mask_snps=False,
        chimera_mut_thresh=4,
        chimera_window=8,
        filter_to="none",
    )
    assert bool(r_ch.air.iloc[0]["lr_chimera"]) and not bool(r_ch.air.iloc[0]["lr_pass_clone"])

    # M3: IMGT leading '.' padding + v_germline_start does NOT double-count germline coordinates
    germ = "ACGT" * 50
    q_full = germ[:50] + "T" + germ[51:]  # SNP at pos 50 (G -> T)
    q_imgt_trunc = "." * 40 + germ[40:50] + "T" + germ[51:]  # leading '.' with v_germline_start=41
    aas = "ACDEFGHIKLMN"
    imgt_df = pd.DataFrame(
        [
            {
                "locus": "TRB",
                "v_call": "TRBV9*01",
                "j_call": f"TRBJ1-{(i % 4) + 1}*01",
                "junction_aa": f"CASS{aas[i]}{aas[(i + 3) % 12]}{aas[(i + 6) % 12]}QYF",
                "v_sequence_alignment": q_full if i < 6 else q_imgt_trunc,
                "v_germline_alignment": germ,
                "v_germline_start": 1 if i < 6 else 41,
            }
            for i in range(12)
        ]
    )
    snps_imgt = pp.discover_germline_snps(imgt_df, min_covering_clones=5, min_freq=0.50, min_v_aligned_nt=100)
    assert len(snps_imgt) == 1 and int(snps_imgt.iloc[0]["pos"]) == 50
    masked_imgt = pp.mask_germline_snps(imgt_df, snps_imgt)
    assert (masked_imgt["lr_snps_masked"] == 1).all()

    # M4: 1 expanded GC clone with 8 single-aa CDR3 SHM variants counts as 1 clone (no false germline SNP)
    exp_df = pd.DataFrame(
        [
            {
                "locus": "IGH",
                "c_call": "IGHM*01",
                "v_call": "IGHV1-80*01",
                "j_call": "IGHJ2*01",
                "junction_aa": f"CARDFG{aas[i]}YFDYW",
                "v_alignment_mixcr": "50|250|390|0|200|SA120G|1500.0",
            }
            for i in range(8)
        ]
    )
    assert len(pp.discover_germline_snps(exp_df, min_covering_clones=5, min_freq=0.50)) == 0

    # M4: 0-subread 5'-extended read cannot inject unpolished 5' errors into a subread-supported UMI consensus
    sub_df = pd.DataFrame(
        {
            "spot_id": ["S1", "S1"],
            "x_um": [0.0, 0.0],
            "y_um": [0.0, 0.0],
            "umi": ["U1", "U1"],
            "locus": ["IGH", "IGH"],
            "clone_id": ["C1", "C1"],
            "v_call": ["IGHV1-1*00", "IGHV1-1*00"],
            "j_call": ["IGHJ1*00", "IGHJ1*00"],
            "junction_aa": ["CARDYYYFDYW", "CARDYYYFDYW"],
            "junction": ["TGTGCGAGAGATTACTACTACTTTGACTACTGG"] * 2,
            "productive": [True, True],
            "vdj_sequence": ["ACGT" * 40, "ACGT" * 60],
            "r2c2_repeats": [8, 0],
            "is_racon": [True, False],
            "v_alignment_mixcr": [
                "150|300|390|0|150||1500.0",
                "50|300|390|0|250|SA60GSC70TSG80A|2100.0",
            ],
            "j_alignment_mixcr": ["0|40|50|150|190||400.0", "0|40|50|250|290||400.0"],
        }
    )
    cons_sub = pp.consensus_long_reads(sub_df, level="umi")
    assert len(cons_sub) == 1 and int(cons_sub.iloc[0]["lr_v_substitutions"]) == 0

    # M2: bcr.shm in AIRR mode masks AIRR even when v_alignment_mixcr is present, and trims 5' indels/chimeras
    g_airr = "ACGT" * 40
    q_airr = "----" + "ACGT" * 39  # indel inside first 10 nt trimmed by trim_5prime_nt=10
    q_airr2 = "TTTTTT" + g_airr[6:50] + "T" + g_airr[51:]  # 6-nt chimera inside TSO trim + germline SNP at pos 50
    df_shm = pd.DataFrame(
        {
            "spot_id": ["S1", "S2"],
            "v_call": ["IGHV1-1*01", "IGHV1-1*01"],
            "c_call": ["IGHG1", "IGHG1"],
            "consensus_count": [50, 50],
            "v_sequence_alignment": [q_airr, q_airr2],
            "v_germline_alignment": [g_airr, g_airr],
            "v_alignment_mixcr": ["0|160|390|0|160||1500.0", "0|160|390|0|160||1500.0"],
        }
    )
    out_shm = bcr.shm(
        df_shm,
        mixcr_alignment=None,
        baseline=None,
        min_aligned_nt=100,
        trim_5prime_nt=10,
        max_indels=0,
        chimera_window=(6, 10),
        germline_snps=[("IGHV1-1", 50, "T")],
    )
    assert out_shm["shm_evaluable"].tolist() == [True, True]
    assert out_shm["shm_mismatches"].tolist() == [0, 0]

    # C3: mixcr_lineage_tips validates missing traits eagerly with a helpful error
    with pytest.raises(KeyError, match=r"bcr\.isotype"):
        bcr.mixcr_lineage_tips(df_ch, traits=("isotype",))

    # M4: rescue_tcr_v_indels still prefers stop-free TCR reads over internal-stop TCR reads inside a UMI cluster
    tcr_pair = pd.DataFrame(
        {
            "spot_id": ["S1", "S1"],
            "x_um": [0.0, 0.0],
            "y_um": [0.0, 0.0],
            "umi": ["U1", "U1"],
            "locus": ["TRB", "TRB"],
            "clone_id": ["T1", "T1"],
            "v_call": ["TRBV1*00", "TRBV1*00"],
            "j_call": ["TRBJ1-1*00", "TRBJ1-1*00"],
            "junction_aa": ["CASSLGYEQYF", "CASSLGYEQYF"],
            "junction": ["TGTGCCAGCAGCTTGGGCTACGAGCAGTACTTC"] * 2,
            "productive": [True, True],
            "aaSeqFR1": ["QVTL*STOP", "QVTLKPGQ"],
            "vdj_sequence": ["ACGT" * 45, "ACGT" * 45],
            "v_alignment_mixcr": ["100|260|390|0|160||1500.0", "100|260|390|0|160||1500.0"],
            "j_alignment_mixcr": ["0|40|50|160|200||400.0", "0|40|50|160|200||400.0"],
        }
    )
    r_tcr = pp.preprocess_long_read(
        tcr_pair, technology="r2c2", min_subreads=0, mask_snps=False, rescue_tcr_v_indels=True
    )
    assert len(r_tcr.air) == 1 and bool(r_tcr.air.iloc[0]["lr_full_productive"])

    # Minor 4: _none_evaluable warning reports max_indels & chimera_window exclusion counts
    bad_ind_df = pd.DataFrame(
        {
            "spot_id": ["S1"],
            "v_call": ["IGHV1-1*01"],
            "c_call": ["IGHG1"],
            "consensus_count": [50],
            "v_alignment_mixcr": ["100|260|390|0|160|DC120|1400.0"],
        }
    )
    with pytest.warns(bcr.SHMWarning, match="max_indels"):
        bcr.shm(bad_ind_df, mixcr_alignment="v_alignment_mixcr", baseline=None, min_aligned_nt=100, max_indels=0)
