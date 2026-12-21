"""idc.get.pu_diagnostics (numbers about the PU iterations) and the in_projection column of idc.get.de_results."""
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import idc
from idc.pu import fit_pu, pu_diagnostics
from helpers import tiny_config

KEYS = dict(donor_key="donor", condition_key="condition", case="case", control="control", celltype_key="cell_type")


def _toy():
    """Toy data with two genes matching the default ``exclude_genes`` and one gene that control cells do not express."""
    data = idc.datasets.make_toy(n_donors_case=4, n_donors_control=4, n_cells_per_donor=80, n_genes=100)
    names = list(data.var_names)
    names[:3] = ["MT-CO1", "RPL3", "caseonly"]
    data.var_names = names
    counts = data.layers["counts"].tolil()
    case = (data.obs.condition == "case").to_numpy()
    counts[:, 2] = np.where(case & (np.arange(data.n_obs) % 3 == 0), 5, 0)[:, None]
    data.layers["counts"] = sp.csr_matrix(counts)
    return data


@pytest.fixture(scope="module")
def fitted():
    data = _toy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # reaching max_iter gives no warning
        model = idc.tl.fit(data, **KEYS, return_model=True, verbose=False)
    idc.tl.within_donor_test(data, model, celltype="Beta", min_cells_per_state=5, verbose=False)
    return data, model


def test_one_row_per_celltype_and_fit(fitted):
    data, _ = fitted
    table = idc.get.pu_diagnostics(data)
    assert len(table) == 2 * 9 and not {"converged", "status", "pu_status"} & set(table.columns)
    beta = idc.get.pu_diagnostics(data, "Beta")
    assert set(beta.celltype) == {"Beta"} and list(beta.fold) == ["full", *map(str, range(8))]
    folds = data.uns["idc"]["folds"].query("celltype == 'Beta'")
    assert list(beta.heldout_donors) == ["", *folds.sort_values("fold").donor]
    assert list(beta.n_case_cells) == [320 - 80 * ("case" in d) for d in ["", *folds.sort_values("fold").condition]]
    with pytest.raises(KeyError, match="not fitted"):
        idc.get.pu_diagnostics(data, "Delta")
    assert "pu_status" not in idc.get.celltype_summary(data)


def test_numbers_are_consistent(fitted):
    t = idc.get.pu_diagnostics(fitted[0])
    assert (t.max_iterations == 5).all() and t.n_iterations.between(1, 5).all()
    assert (t.n_changed_last == t.n_added_last + t.n_removed_last).all()
    np.testing.assert_allclose(t.fraction_changed_last, t.n_changed_last / t.n_case_cells)
    np.testing.assert_allclose(t.fraction_positive, t.n_positive / t.n_case_cells)
    kept = t.n_positive - t.n_added_last
    np.testing.assert_allclose(t.jaccard_last, kept / (kept + t.n_changed_last))
    # the iterations end early only when no label changed
    assert (t.n_changed_last[t.n_iterations < t.max_iterations] == 0).all()


@pytest.mark.parametrize("max_iter", [1, 3, 200])
def test_matches_labels_recomputed_from_the_iterations(max_iter):
    """Against the membership arrays of a low-level fit with one donor too small for PU training."""
    rng = np.random.default_rng(3)
    donors = np.repeat(["H0", "H1", "H2", "D0", "D1", "D2"], [40, 40, 40, 40, 40, 2])
    conditions = np.where(np.char.startswith(donors, "H"), "Healthy", "Disease")
    scores = rng.normal(size=(len(donors), 2))
    scores[(conditions == "Disease") & (rng.random(len(donors)) < 0.5), 0] += 1.5
    mapping = tiny_config().to_dict()
    mapping["pu"].update(max_iter=max_iter, membership_threshold=0.5)
    fit = fit_pu(scores, sample_ids=donors, conditions=conditions, config=type(tiny_config()).from_mapping(mapping))
    d, last = pu_diagnostics(fit), fit.iteration_history[-1]
    before, after = set(last.membership_before), set(np.flatnonzero(fit.final_effective_membership))
    assert d["n_iterations"] == len(fit.iteration_history) and d["max_iterations"] == max_iter
    assert d["n_case_cells"] == 80  # D2 (2 cells) takes no part
    assert (d["n_added_last"], d["n_removed_last"]) == (len(after - before), len(before - after))
    assert d["n_changed_last"] == len(after ^ before) and d["n_positive"] == len(after)
    assert d["n_positive_initial"] == fit.initialization.effective_pseudo_positive_mask.sum()
    if max_iter == 200:
        assert d["n_iterations"] < 200 and d["n_changed_last"] == 0 and d["jaccard_last"] == 1


def test_kept_by_h5ad_and_by_save_load(fitted, tmp_path):
    data, model = fitted
    table = idc.get.pu_diagnostics(data)
    data.write_h5ad(tmp_path / "a.h5ad")
    back = ad.read_h5ad(tmp_path / "a.h5ad")
    pd.testing.assert_frame_equal(idc.get.pu_diagnostics(back), table, check_dtype=False)
    idc.save(model, tmp_path / "model")
    loaded = idc.load(tmp_path / "model")
    pd.testing.assert_frame_equal(idc.get.pu_diagnostics(model), table)
    pd.testing.assert_frame_equal(idc.get.pu_diagnostics(loaded), table)
    pd.testing.assert_frame_equal(idc.get.pu_diagnostics(loaded, "Beta"), idc.get.pu_diagnostics(data, "Beta"))


def test_results_of_earlier_versions(fitted, tmp_path):
    data, model = fitted
    old = data.copy()
    del old.uns["idc"]["pu_diagnostics"]
    old.uns["idc"]["celltype_summary"]["pu_status"] = "UNCONVERGED"
    assert "pu_status" not in idc.get.celltype_summary(old)
    with pytest.raises(KeyError, match="earlier version"):
        idc.get.pu_diagnostics(old)
    root = idc.save(model, tmp_path / "old")
    for path in root.glob("celltype_*/*.json"):
        meta = json.loads(path.read_text())
        del meta["pu"]["diagnostics"]
        path.write_text(json.dumps(meta))
    loaded = idc.load(root)
    cells = data[(data.obs.cell_type == "Beta").to_numpy()]
    np.testing.assert_array_equal(loaded.predict(cells, "Beta"), model.predict(cells, "Beta"))
    with pytest.raises(KeyError, match="earlier version"):
        idc.get.pu_diagnostics(loaded)


def test_de_results_marks_genes_in_the_projection(fitted):
    data, model = fitted
    de = idc.get.de_results(data, "Beta", tested_only=False)
    used = set(idc.get.gene_contributions(data, "Beta").gene)
    assert set(de.gene[de.in_projection]) == used == set(model.celltypes["Beta"].full.projection_fit.gene_names)
    outside = set(de.gene[~de.in_projection])
    assert {"MT-CO1", "RPL3", "caseonly"} <= outside
    assert "in_projection" not in data.uns["idc"]["de"]  # the stored table is unchanged
    pd.testing.assert_frame_equal(de.drop(columns="in_projection"), data.uns["idc"]["de"])
    fewer = idc.get.de_results(data[:, data.var_names != "MT-CO1"], "Beta", tested_only=False).set_index("gene")
    assert fewer.in_projection.isna().sum() == 1 and fewer.in_projection.isna()["MT-CO1"]
