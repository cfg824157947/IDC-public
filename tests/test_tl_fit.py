"""idc.tl.fit / idc.get / idc.save / idc.load against hand-written calls of the low-level functions."""
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.model_selection import GroupKFold

import idc
from helpers import tl_adata
from idc import IDCConfig, fit_idc, fit_pu, predict_pu, transform_cells
from idc.tl import DEFAULT_EXCLUDE

KEYS = dict(donor_key="donor", condition_key="condition", case="Disease", control="Healthy")


def _fit(data, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return idc.tl.fit(data, **{**KEYS, "celltype_key": "celltype", **kwargs})


# ------------------------------------------------------------------------------------- hand-written reference pipeline
def _manual_genes(adata, train_mask, min_cpm=1.0):
    """Genes not matching DEFAULT_EXCLUDE whose mean donor-pseudobulk CPM over the training donors exceeds min_cpm."""
    counts = pd.DataFrame(adata.layers["counts"][train_mask].toarray(), columns=adata.var_names)
    pseudo = counts.groupby(adata.obs.donor.to_numpy()[train_mask]).sum()
    cpm = pseudo.div(pseudo.sum(axis=1), axis=0) * 1e6
    keep = (cpm.mean(axis=0) > min_cpm) & ~np.array([re.search(DEFAULT_EXCLUDE, g) is not None for g in adata.var_names])
    return list(adata.var_names[keep.to_numpy()])


def _manual_config(**overrides):
    mapping = {"data": {"expression_source": "X", "upstream_transform": "identity", "control_label": "Healthy",
                        "case_label": "Disease", "donor_key": "donor"}}
    mapping.update(overrides)
    return IDCConfig.from_mapping(mapping)


def _manual_input(adata, mask, genes, values=None):
    values = adata.layers["counts"] if values is None else values
    X = sp.csr_matrix(values, dtype=np.float64)[np.flatnonzero(mask)][:, adata.var_names.get_indexer(genes)]
    return ad.AnnData(X, obs=adata.obs.loc[mask, ["donor", "condition"]].astype(str).copy(),
                      var=pd.DataFrame(index=genes))


def _manual_fit(adata, train_mask, values=None, config=None):
    config = config or _manual_config()
    genes = _manual_genes(adata, train_mask)
    data = _manual_input(adata, train_mask, genes, values)
    idc_fit = fit_idc(data, sample_key="donor", condition_key="condition", config=config,
                      execution_mode="sparse_safe_condition_weighted")
    pu_fit = fit_pu(transform_cells(idc_fit, data, config=config), sample_key="donor", condition_key="condition",
                    config=config)
    assert pu_fit.status.value != "FAILED"
    return idc_fit, pu_fit, genes, config


def _manual_predict(adata, fitted, mask, values=None):
    idc_fit, pu_fit, genes, config = fitted
    scores = transform_cells(idc_fit, _manual_input(adata, mask, genes, values), config=config)
    return predict_pu(pu_fit, scores).disease_like_probability, scores


# --------------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def data():
    return tl_adata()


@pytest.fixture(scope="module")
def type_a(data):
    return data[data.obs.celltype == "A"].copy()


@pytest.fixture(scope="module")
def lodo(data):
    out = data.copy()
    model = _fit(out, mode="lodo", return_model=True)
    return out, model


def _labelled(adata):
    return adata.obs.condition.isin(["Disease", "Healthy"]).to_numpy()


# ------------------------------------------------------------------------------------------------------------ tests
def test_a_full_mode_matches_manual_low_level_calls(type_a):
    out = type_a.copy()
    _fit(out, celltype_key=None, mode="full")
    fitted = _manual_fit(type_a, _labelled(type_a))
    everything = np.ones(type_a.n_obs, bool)
    expected, scores = _manual_predict(type_a, fitted, everything)
    np.testing.assert_array_equal(out.obs.idc_score_full.to_numpy(), expected)
    np.testing.assert_array_equal(out.obs.idc_score.to_numpy(), expected)
    np.testing.assert_array_equal(out.obsm["X_idc"], scores.cell_score)
    assert out.obs.idc_fold.isna().all()
    theta = pd.DataFrame(fitted[0].gene_theta, index=fitted[0].gene_names)
    np.testing.assert_array_equal(out.varm["idc_loading_1"]["all"].loc[theta.index], theta[0])
    np.testing.assert_array_equal(out.varm["idc_loading_2"]["all"].loc[theta.index], theta[1])
    genes = idc.score_genes(fitted[0], fitted[1], config=fitted[3])
    np.testing.assert_array_equal(out.varm["idc_contribution"]["all"].loc[list(genes.gene_names)],
                                  genes.component_magnitude_gene_score)


@pytest.mark.parametrize("donor", ["D1", "H0"])
def test_b_lodo_score_matches_model_fitted_without_that_donor(lodo, type_a, donor):
    out, model = lodo
    cells = (out.obs.celltype == "A") & (out.obs.donor == donor)
    train = _labelled(type_a) & (type_a.obs.donor != donor).to_numpy()
    fitted = _manual_fit(type_a, train)
    expected, _ = _manual_predict(type_a, fitted, (type_a.obs.donor == donor).to_numpy())
    np.testing.assert_array_equal(out.obs.loc[cells, "idc_score"].to_numpy(), expected)
    fold = int(out.obs.loc[cells, "idc_fold"].iloc[0])
    assert model.celltypes["A"].fold_donors[fold] == (donor,)
    assert list(model.celltypes["A"].genes(fold)) == fitted[2]
    # rareH0 is expressed only in H0: selected only when H0 is a training donor
    assert ("rareH0" in fitted[2]) == (donor != "H0")


def test_c_kfold_assignment_matches_groupkfold(data):
    out = data.copy()
    _fit(out, mode="kfold", n_splits=4, pu_support={"minimum_donors_per_class": 2})
    a = (out.obs.celltype == "A").to_numpy() & _labelled(out)
    groups = out.obs.donor.to_numpy()[a]
    expected = np.empty(a.sum(), int)
    for f, (_, test) in enumerate(GroupKFold(n_splits=4).split(np.zeros((a.sum(), 1)), groups=groups)):
        expected[test] = f
    np.testing.assert_array_equal(out.obs.idc_fold.to_numpy()[a].astype(int), expected)
    folds = out.uns["idc"]["folds"]
    recorded = folds[folds.celltype == "A"].set_index("donor").fold
    assert recorded.to_dict() == dict(zip(groups, expected))
    assert out.uns["idc"]["score_mode"] == "kfold"


def test_d_heldout_condition_is_mean_of_fold_models(lodo):
    out, model = lodo
    pre = (out.obs.celltype == "A").to_numpy() & (out.obs.condition == "Pre").to_numpy()
    cells = out[pre]
    folds = model.celltypes["A"].folds
    assert len(folds) == 8
    expected = np.mean([model.predict(cells, "A", fold=k) for k in sorted(folds)], axis=0)
    np.testing.assert_allclose(out.obs.idc_score.to_numpy()[pre], expected, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(out.obs.idc_score_full.to_numpy()[pre], model.predict(cells, "A"))
    assert (out.obs.idc_role[pre] == "heldout_condition").all() and out.obs.idc_fold[pre].isna().all()


def test_e_multiple_celltypes_skip_and_not_target(data):
    out = data.copy()
    with pytest.warns(UserWarning, match="cell type 'C' skipped"):
        idc.tl.fit(out, **KEYS, celltype_key="celltype", mode="full")
    c = (out.obs.celltype == "C").to_numpy()
    assert out.obs.idc_score[c].isna().all() and out.obs.idc_score_full[c].isna().all()
    assert (out.obs.idc_role[c] == "not_target").all() and np.isnan(out.obsm["X_idc"][c]).all()
    assert out.varm["idc_contribution"]["C"].isna().all()
    for key in ("idc_contribution", "idc_loading_1"):
        a = out.varm[key]["A"]
        assert a[["MT-CO1", "RPL3"]].isna().all() and a.drop(["MT-CO1", "RPL3"]).notna().all()
    summary = idc.get.celltype_summary(out).set_index("celltype")
    assert summary.loc["C", "status"] == "failed" and "PU FAILED" in summary.loc["C", "reason"]
    assert summary.loc["A", "status"] == "ok" and summary.loc["A", "test"] == "mannwhitneyu_exact_greater"
    # celltypes restricts the targets
    only_a = data.copy()
    _fit(only_a, mode="full", celltypes=["A"])
    b = (only_a.obs.celltype == "B").to_numpy()
    assert only_a.obs.idc_score[b].isna().all() and (only_a.obs.idc_role[b] == "not_target").all()
    assert list(only_a.uns["idc"]["celltype_summary"].celltype) == ["A"]


def test_f_log1p_cp10k_matches_manual_normalization(type_a):
    out = type_a.copy()
    _fit(out, celltype_key=None, mode="full", normalize="log1p_cp10k")
    counts = sp.csr_matrix(type_a.layers["counts"], dtype=np.float64)
    norm = sp.csr_matrix(sp.diags(1e4 / np.asarray(counts.sum(axis=1)).ravel()) @ counts)
    norm.data = np.log1p(norm.data)
    fitted = _manual_fit(type_a, _labelled(type_a), values=norm)
    expected, _ = _manual_predict(type_a, fitted, np.ones(type_a.n_obs, bool), values=norm)
    np.testing.assert_array_equal(out.obs.idc_score_full.to_numpy(), expected)


def test_g_h5ad_roundtrip_keeps_tables(lodo, tmp_path):
    out, _ = lodo
    path = tmp_path / "fitted.h5ad"
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    for key in ("celltype_summary", "donor_burden", "folds"):
        pd.testing.assert_frame_equal(back.uns["idc"][key].reset_index(drop=True),
                                      out.uns["idc"][key].reset_index(drop=True), check_dtype=False)
    assert back.uns["idc"]["score_mode"] == "lodo"
    assert isinstance(back.uns["idc"]["params"], str) and isinstance(back.uns["idc"]["config"], str)
    assert idc.get.params(back) == idc.get.params(out)
    assert idc.get.params(back)["case"] == "Disease" and idc.get.params(back)["exclude_genes"] == DEFAULT_EXCLUDE
    assert idc.get.config(back) == idc.get.config(out)
    assert IDCConfig.from_mapping(idc.get.config(back)).to_dict() == idc.get.config(out)
    for key in ("idc_loading_1", "idc_loading_2", "idc_contribution"):
        pd.testing.assert_frame_equal(back.varm[key], out.varm[key], check_dtype=False, check_column_type=False,
                                      check_index_type=False)
    pd.testing.assert_frame_equal(idc.get.donor_burden(back, "A"), idc.get.donor_burden(out, "A"), check_dtype=False)


def test_h_save_load_roundtrip_predictions(lodo, tmp_path):
    out, model = lodo
    cells = out[(out.obs.celltype == "A").to_numpy()]
    idc.save(model, tmp_path / "model")
    loaded = idc.load(tmp_path / "model")
    assert set(loaded.celltypes) == {"A", "B"}
    for fold in ["full", 0, 5]:
        np.testing.assert_array_equal(loaded.predict(cells, "A", fold=fold), model.predict(cells, "A", fold=fold))
    np.testing.assert_array_equal(loaded.predict(cells, "A"), cells.obs.idc_score_full.to_numpy())
    assert loaded.celltypes["A"].fold_donors == model.celltypes["A"].fold_donors
    with pytest.raises(FileExistsError):
        idc.save(model, tmp_path / "model")


def test_get_functions(lodo):
    out, _ = lodo
    burden = idc.get.donor_burden(out, "A")
    assert set(burden.role) == {"train", "heldout_condition"} and len(burden) == 10
    held = out.obs[(out.obs.celltype == "A")].groupby("donor", observed=True).idc_score.mean()
    np.testing.assert_allclose(burden.set_index("donor").burden.loc[held.index], held, rtol=1e-12)
    full = idc.get.donor_burden(out, "A", score="full")
    np.testing.assert_array_equal(full.burden, full.burden_full)
    top = idc.get.gene_contributions(out, "A", n_top=3)
    assert list(top.columns) == ["gene", "contribution", "loading_1", "loading_2", "rank"]
    assert list(top["rank"]) == [1, 2, 3] and top.contribution.is_monotonic_decreasing
    sub = idc.get.subset(out, "A", include_heldout_condition=False)
    assert sub.is_view and set(sub.obs.celltype) == {"A"} and set(sub.obs.condition) == {"Disease", "Healthy"}
    assert idc.get.subset(out, "A").n_obs == (out.obs.celltype == "A").sum()
    with pytest.raises(KeyError):
        idc.get.gene_contributions(out, "Z")


def test_burden_test_and_summary(lodo):
    out, _ = lodo
    from scipy import stats
    burden = idc.get.donor_burden(out, "B")
    x = burden[burden.condition == "Disease"].burden
    y = burden[burden.condition == "Healthy"].burden
    res = stats.mannwhitneyu(x, y, alternative="greater", method="exact")
    row = idc.get.celltype_summary(out).set_index("celltype").loc["B"]
    assert row.mwu_U == res.statistic and row.mwu_p == res.pvalue and row.auroc == res.statistic / 16
    assert row.n_donors_case == 4 and row.n_donors_control == 4 and row.n_donors_heldout_condition == 2
    assert row.score_mode == "lodo" and row.pu_status in {"CONVERGED", "UNCONVERGED"}


def test_copy_n_jobs_and_overrides(data, type_a):
    original = type_a.copy()
    copied = _fit(original, celltype_key=None, mode="lodo", copy=True)
    assert "idc_score" not in original.obs and "idc" not in original.uns
    threaded = _fit(type_a.copy(), celltype_key=None, mode="lodo", n_jobs=3, copy=True)
    np.testing.assert_array_equal(threaded.obs.idc_score, copied.obs.idc_score)
    with pytest.warns(UserWarning, match=re.escape("pu.max_iter=7 is overridden by 3")):
        idc.tl.fit(type_a.copy(), **KEYS, celltype_key=None, mode="full", pu_max_iter=3, config={"pu": {"max_iter": 7}})
    out = type_a.copy()
    _fit(out, celltype_key=None, mode="full", pu_max_iter=3)
    assert idc.get.config(out)["pu"]["max_iter"] == 3
    assert out.uns["idc"]["version"]["idc"] == idc.__version__


def test_input_validation(type_a):
    with pytest.raises(KeyError):
        idc.tl.fit(type_a.copy(), **KEYS, celltype_key=None, layer="missing")
    bad = type_a.copy()
    bad.layers["counts"] = bad.layers["counts"].astype(float) * 0.5
    with pytest.raises(ValueError, match="non-integer"):
        idc.tl.fit(bad, **KEYS, celltype_key=None)
    bad.layers["counts"] = -type_a.layers["counts"].astype(float)
    with pytest.raises(ValueError, match="negative"):
        idc.tl.fit(bad, **KEYS, celltype_key=None)
    with pytest.raises(ValueError, match="case value"):
        idc.tl.fit(type_a.copy(), **{**KEYS, "case": "AD"}, celltype_key=None)
    with pytest.raises(ValueError, match="control value"):
        idc.tl.fit(type_a.copy(), **{**KEYS, "control": "CTRL"}, celltype_key=None)
    with pytest.raises(ValueError, match="celltypes not found"):
        idc.tl.fit(type_a.copy(), **KEYS, celltype_key="celltype", celltypes=["Z"])
