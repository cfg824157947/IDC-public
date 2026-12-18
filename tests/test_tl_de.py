"""idc.tl.within_donor_test / idc.get.de_results against hand-built inputs to the low-level DL test."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import idc
import idc.within_donor_dl as wdl
from helpers import tl_adata
from idc.within_donor_nb import LeaveGeneOutScores
from idc.within_sample_de import WithinSampleDEError

KEYS = dict(donor_key="donor", condition_key="condition", case="Disease", control="Healthy", celltype_key="celltype")
DL_ARGS = dict(n_bins=6, threshold=0.5, min_cells_per_state=20, min_total=3, min_samples_nonzero=2, min_donors=2)


def _fit(mode, **kwargs):
    data = tl_adata()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = idc.tl.fit(data, **KEYS, mode=mode, return_model=True, **kwargs)
    return data, model


@pytest.fixture(scope="module")
def lodo():
    data, model = _fit("lodo")
    idc.tl.within_donor_test(data, model, celltype="A")
    return data, model


@pytest.fixture(scope="module")
def kfold():
    return _fit("kfold", n_splits=4, pu_support={"minimum_donors_per_class": 2})


# --------------------------------------------------------------------------------------- hand-built low-level call
def _manual_genes(data, celltype):
    """Mean donor-pseudobulk CPM over the case and control donors of celltype > 1; no exclude_genes."""
    mask = (data.obs.celltype == celltype) & data.obs.condition.isin(["Disease", "Healthy"])
    counts = pd.DataFrame(data.layers["counts"][mask.to_numpy()].toarray(), columns=data.var_names)
    pseudo = counts.groupby(data.obs.donor[mask].to_numpy()).sum()
    cpm = pseudo.div(pseudo.sum(axis=1), axis=0) * 1e6
    return list(data.var_names[(cpm.mean(axis=0) > 1.0).to_numpy()])


def _manual_dl(data, model, celltype, fold_of_donor, score_col, **dl_args):
    case = ((data.obs.celltype == celltype) & (data.obs.condition == "Disease")).to_numpy()
    sub = data[case]
    genes = _manual_genes(data, celltype)
    C = sp.csr_matrix(sub.layers["counts"], dtype=np.float64)[:, sub.var_names.get_indexer(genes)]
    donor = sub.obs.donor.astype(str).to_numpy()
    score = sub.obs[score_col].to_numpy()
    lg = {}
    for d in sorted(set(donor)):
        state = model.celltypes[celltype].state(fold_of_donor(d))
        fit_genes = list(state.projection_fit.input_gene_names)
        rows = donor == d
        expression = sp.csr_matrix(sub.layers["counts"], dtype=np.float64)[np.flatnonzero(rows)][
            :, sub.var_names.get_indexer(fit_genes)]
        lg[d] = LeaveGeneOutScores.from_compact_state(state, expression, fit_genes, genes)
        np.testing.assert_allclose(lg[d].full, score[rows], rtol=0, atol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return wdl.within_donor_test(C, donor, score, genes, lg, **{**DL_ARGS, **dl_args}), genes


def _check_against(data, celltype, manual):
    (table, slopes, ranges, info), genes = manual
    de = idc.get.de_results(data, celltype, tested_only=False)
    assert list(de.gene) == genes
    expected = table.reset_index(names="gene")
    for column in ["DL_log2", "DL_SE_log2", "DL_z", "DL_p", "DL_BH", "delta_log2", "I2", "v2_log2FC", "v2_BH"]:
        np.testing.assert_array_equal(de[column].to_numpy(float), expected[column].to_numpy(float))
    assert de.tested.tolist() == expected.tested.tolist()
    assert de.n_donors_fit.tolist() == expected.n_donors_fit.tolist()
    long = data.uns["idc"]["de_donor"]
    long = long[long.celltype == celltype]
    pivot = long.pivot(index="gene", columns="donor", values="log2_effect").loc[genes, list(slopes.columns)]
    np.testing.assert_array_equal(pivot.to_numpy(), slopes.to_numpy())
    pivot = long.pivot(index="gene", columns="donor", values="score_range").loc[genes, list(ranges.columns)]
    np.testing.assert_array_equal(pivot.to_numpy(), ranges.to_numpy())
    stored = data.uns["idc"]["de_info"][celltype]
    assert list(stored["donors"]) == [str(d) for d in info["donors"]]
    assert stored["n_donors"] == info["n_donors"] and stored["delta_factor"] == info["delta_factor"]
    assert stored["v2_info"]["n_tested"] == info["v2_info"]["n_tested"]


# ------------------------------------------------------------------------------------------------------------ tests
def test_a_lodo_matches_manual_low_level_call(lodo):
    data, model = lodo
    folds = model.celltypes["A"].fold_donors
    fold_of = {d: f for f, held in folds.items() for d in held}
    _check_against(data, "A", _manual_dl(data, model, "A", fold_of.__getitem__, "idc_score"))
    info = data.uns["idc"]["de_info"]["A"]
    assert info["score"] == "heldout" and info["score_mode"] == "lodo"
    assert list(info["lgo_model"]) == [str(fold_of[d]) for d in ["D0", "D1", "D2", "D3"]]
    assert info["n_test_genes"] == len(_manual_genes(data, "A")) and info["test_genes"] == "default"
    assert idc.get.de_results(data, "A").tested.all()


def test_b_kfold_lgo_comes_from_the_fold_holding_the_donor(kfold):
    data, model = kfold
    idc.tl.within_donor_test(data, model, celltype="A", min_cells_per_state=10)
    folds = data.uns["idc"]["folds"]
    folds = folds[folds.celltype == "A"]
    fold_of = dict(zip(folds.donor, folds.fold))
    info = data.uns["idc"]["de_info"]["A"]
    assert list(info["lgo_model"]) == [str(fold_of[d]) for d in ["D0", "D1", "D2", "D3"]]
    _check_against(data, "A", _manual_dl(data, model, "A", fold_of.__getitem__, "idc_score", min_cells_per_state=10))
    # another fold's model does not reproduce the held-out score of D0
    other = next(f for f in model.celltypes["A"].folds if f != fold_of["D0"])
    with pytest.raises(AssertionError):
        _manual_dl(data, model, "A", lambda d: other, "idc_score")


def test_c_full_score_warns_and_uses_full_model(lodo):
    data, model = lodo
    data = data.copy()
    with pytest.warns(UserWarning, match="full model"):
        idc.tl.within_donor_test(data, model, celltype="A", score="full")
    info = data.uns["idc"]["de_info"]["A"]
    assert info["score"] == "full" and set(info["lgo_model"]) == {"full"}
    _check_against(data, "A", _manual_dl(data, model, "A", lambda d: "full", "idc_score_full"))


def test_d_only_case_donor_cells_reach_the_low_level_test(lodo, monkeypatch):
    data, model = lodo
    seen = {}
    original = wdl.within_donor_test

    def spy(C, donor, score, genes, lg, **kwargs):
        seen.update(n=C.shape[0], donors=set(donor), lg=set(lg), kwargs=kwargs)
        return original(C, donor, score, genes, lg, **kwargs)

    monkeypatch.setattr(wdl, "within_donor_test", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        idc.tl.within_donor_test(data.copy(), model, celltype="A")
    case_a = ((data.obs.celltype == "A") & (data.obs.condition == "Disease")).sum()
    assert seen["n"] == case_a
    assert seen["donors"] == seen["lg"] == {"D0", "D1", "D2", "D3"}
    assert seen["kwargs"] == DL_ARGS


def test_e_test_genes_keep_genes_excluded_from_fitting(lodo):
    data, _ = lodo
    genes = set(idc.get.de_results(data, "A", tested_only=False).gene)
    assert {"MT-CO1", "RPL3"} <= genes
    assert data.varm["idc_contribution"]["A"][["MT-CO1", "RPL3"]].isna().all()


def test_f_rerun_replaces_rows_of_that_celltype_only(lodo):
    data, model = lodo
    data = data.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        idc.tl.within_donor_test(data, model, celltype="B")
        n_a = (data.uns["idc"]["de"].celltype == "A").sum()
        before_b = idc.get.de_results(data, "B", tested_only=False)
        idc.tl.within_donor_test(data, model, celltype="A", test_genes=["gene0", "gene1", "gene2", "MT-CO1"])
    de = data.uns["idc"]["de"]
    assert n_a == 31 and list(de[de.celltype == "A"].gene) == ["gene0", "gene1", "gene2", "MT-CO1"]
    pd.testing.assert_frame_equal(idc.get.de_results(data, "B", tested_only=False), before_b)
    donor_rows = data.uns["idc"]["de_donor"]
    assert set(donor_rows[donor_rows.celltype == "A"].gene) == {"gene0", "gene1", "gene2", "MT-CO1"}
    assert data.uns["idc"]["de_info"]["A"]["test_genes"] == "user" and "B" in data.uns["idc"]["de_info"]


def test_g_dl_arguments_reach_the_low_level_test(lodo):
    data, model = lodo
    data = data.copy()
    base = idc.get.de_results(data, "A").shape[0]
    idc.tl.within_donor_test(data, model, celltype="A", min_donors=5)
    assert base > 0 and idc.get.de_results(data, "A").shape[0] == 0
    assert data.uns["idc"]["de_info"]["A"]["min_donors"] == 5
    with pytest.raises(WithinSampleDEError, match="cell type 'A'.*fewer than two donors"):
        idc.tl.within_donor_test(data, model, celltype="A", min_cells_per_state=61)
    with pytest.raises(ValueError, match="cell type 'A'.*n_bins"):
        idc.tl.within_donor_test(data, model, celltype="A", n_bins=2)


def test_h_h5ad_roundtrip_keeps_de_tables(lodo, tmp_path):
    data, _ = lodo
    path = tmp_path / "de.h5ad"
    data.write_h5ad(path)
    back = ad.read_h5ad(path)
    for key in ("de", "de_donor"):
        pd.testing.assert_frame_equal(back.uns["idc"][key].reset_index(drop=True),
                                      data.uns["idc"][key].reset_index(drop=True), check_dtype=False)
    info, back_info = data.uns["idc"]["de_info"]["A"], back.uns["idc"]["de_info"]["A"]
    assert set(back_info) == set(info)
    for key, value in info.items():
        if key == "v2_info":
            assert set(back_info[key]) == set(value)
        elif isinstance(value, list):
            assert list(back_info[key]) == value
        else:
            assert back_info[key] == value
    assert idc.get.params(back) == idc.get.params(data) and idc.get.config(back) == idc.get.config(data)
    pd.testing.assert_frame_equal(idc.get.de_results(back, "A"), idc.get.de_results(data, "A"), check_dtype=False)


def test_mode_full_warns_and_mismatched_model_is_rejected(kfold, lodo):
    data, model = _fit("full")
    with pytest.warns(UserWarning, match="full model"):
        idc.tl.within_donor_test(data, model, celltype="A")
    assert data.uns["idc"]["de_info"]["A"]["score"] == "full"
    with pytest.raises(ValueError, match="score='heldout' is unavailable"):
        idc.tl.within_donor_test(data, model, celltype="A", score="heldout")
    with pytest.raises(ValueError, match="different idc.tl.fit calls"):
        idc.tl.within_donor_test(lodo[0].copy(), kfold[1], celltype="A")
    with pytest.raises(KeyError, match="no fitted model"):
        idc.tl.within_donor_test(lodo[0].copy(), lodo[1], celltype="C")


def test_saved_model_gives_same_de(lodo, tmp_path):
    data, model = lodo
    idc.save(model, tmp_path / "m")
    again = data.copy()
    idc.tl.within_donor_test(again, idc.load(tmp_path / "m"), celltype="A")
    pd.testing.assert_frame_equal(idc.get.de_results(again, "A"), idc.get.de_results(data, "A"))


def test_default_test_genes_use_mean_of_donor_pseudobulk_cpm():
    """With very unequal cells per donor, pooled CPM and the mean of donor-pseudobulk CPMs disagree for rareH0."""
    data = tl_adata()
    h0_a = np.flatnonzero(((data.obs.donor == "H0") & (data.obs.celltype == "A")).to_numpy())
    data = data[np.setdiff1d(np.arange(data.n_obs), h0_a[12:])].copy()  # H0 keeps 12 of its 60 type-A cells
    mask = ((data.obs.celltype == "A") & data.obs.condition.isin(["Disease", "Healthy"])).to_numpy()
    counts = pd.DataFrame(data.layers["counts"][mask].toarray(), columns=data.var_names)
    pseudo = counts.groupby(data.obs.donor.to_numpy()[mask]).sum()
    donor_mean = (pseudo.div(pseudo.sum(axis=1), axis=0) * 1e6).mean(axis=0)["rareH0"]
    pooled = pseudo["rareH0"].sum() / pseudo.to_numpy().sum() * 1e6
    assert pooled < 100 < donor_mean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = idc.tl.fit(data, **KEYS, mode="full", min_cpm=100, celltypes=["A"], return_model=True)
        idc.tl.within_donor_test(data, model, celltype="A", min_cells_per_state=5)
    genes = set(idc.get.de_results(data, "A", tested_only=False).gene)
    assert "rareH0" in genes  # kept by the donor mean; the pooled CPM would have dropped it
    assert "rareH0" in model.celltypes["A"].genes("full")  # fit uses the same rule
