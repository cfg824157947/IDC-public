"""Leading eigenpairs (eigsh, with fallback to eigh) and vectorized PU weights give the results of the full computation."""
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

import idc
from helpers import ATOL, DE_RTOL, FIT_RTOL, assert_close, quickstart_config
from idc import backend, pu

CONFIG = quickstart_config()
FIT = dict(donor_key="donor", condition_key="condition", case="case", control="control", celltype_key="cell_type",
           mode="kfold", n_splits=4, return_model=True, verbose=False)


def _symmetric(eigenvalues, seed=0):
    """Symmetric matrix with the given largest eigenvalues, the others in [-30, 5]."""
    n = 600
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.standard_normal((n, n)))[0]
    values = np.concatenate([eigenvalues, rng.uniform(-30, 5, n - len(eigenvalues))])
    matrix = (basis * values) @ basis.T
    return (matrix + matrix.T) / 2


def _full(matrix, k):
    """Selection from the full decomposition: the k largest signed eigenvalues, in descending order."""
    values, vectors = np.linalg.eigh(matrix)
    selected = np.argsort(values, kind="stable")[::-1][:k]
    return values[selected], vectors[:, selected]


@pytest.mark.parametrize("k", [1, 2, 4])
def test_leading_eigenpairs_match_eigh_and_repeat_exactly(k):
    matrix = _symmetric([20, 15, 11, 8])  # the eigenvalue of largest magnitude is negative and must not be selected
    values, vectors, record = backend.leading_eigenpairs(matrix, k, config=CONFIG)
    expected_values, expected = _full(matrix, k)
    assert record["method"] == "eigsh" and record["reason"] is None and record["relative_gap"] > 1e-3
    assert_close(values, expected_values)
    assert_close(vectors * np.sign(np.sum(vectors * expected, axis=0)), expected)
    with threadpool_limits(limits=1):  # bitwise repeatability is only promised for the same number of threads
        first, again = (backend.leading_eigenpairs(matrix, k, config=CONFIG) for _ in range(2))
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])


@pytest.mark.parametrize("eigenvalues", [[20, 15, 15 - 1e-6], [20, 15, 15], [15 + 1e-6, 15, 8], [15, 15, 15]],
                         ids=["2nd~3rd", "2nd=3rd", "1st~2nd", "triple"])
def test_close_eigenvalues_use_eigh(eigenvalues):
    matrix = _symmetric(eigenvalues)
    values, vectors, record = backend.leading_eigenpairs(matrix, 2, config=CONFIG)
    assert (record["method"], record["reason"]) == ("eigh", "close_eigenvalues") and record["relative_gap"] < 1e-3
    # the result is the one of the full decomposition itself, not just close to it
    assert_close(values, _full(matrix, 2)[0])
    residual = matrix @ vectors - vectors * values
    assert np.abs(residual).max() < 1e-12 * np.linalg.norm(matrix)


def test_other_fallbacks(monkeypatch):
    matrix = _symmetric([20, 15, 11])
    small = matrix[:100, :100]
    assert backend.leading_eigenpairs(small, 2, config=CONFIG)[2]["reason"] == "few_genes"
    assert backend.leading_eigenpairs(np.zeros((600, 600)), 2, config=CONFIG)[2]["reason"] == "zero_or_nonfinite_matrix"
    monkeypatch.setattr(backend, "_PARTIAL_EIGEN_RESTARTS", 1)
    matrix = _symmetric(np.linspace(20, 15, 200))
    values, vectors, record = backend.leading_eigenpairs(matrix, 2, config=CONFIG)
    assert (record["method"], record["reason"]) == ("eigh", "not_converged")
    assert_close(values, _full(matrix, 2)[0])


def _population_loop(sample_ids, controls, membership, config):
    """The cell-by-cell computation that ``pu._fit_population`` replaced."""
    indices = np.flatnonzero(controls | membership)
    labels = np.where(membership[indices], 1, 0)
    donors = [set(), set()]
    for i, y in zip(indices, labels):
        donors[int(y)].add(sample_ids[i])
    weights = np.zeros(len(indices))
    for j, (i, y) in enumerate(zip(indices, labels)):
        count = int(np.sum((sample_ids == sample_ids[i]) & (membership if y else controls)))
        weights[j] = len(indices) / (2.0 * len(donors[int(y)]) * count)
    return indices, labels, weights


@pytest.mark.parametrize("seed", range(5))
def test_pu_weights_are_identical_to_the_loop(seed):
    rng = np.random.default_rng(seed)
    n_donors = int(rng.integers(4, 14))
    donor = rng.choice(n_donors, size=900, p=rng.dirichlet(np.full(n_donors, 2.0)))
    samples = np.array([f"d{d}" for d in donor], dtype=object) if seed % 2 else donor.astype(object)
    case = donor % 2 == 1
    membership = case & (rng.random(900) < 0.3)
    controls = ~case & (donor != 0)  # donor 0 is left out, as for donors with too few cells
    actual, expected = (f(samples, controls, membership, CONFIG) for f in (pu._fit_population, _population_loop))
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype


def _analysis(seed, n_genes):
    data = idc.datasets.make_toy(n_donors_case=4, n_donors_control=4, n_cells_per_donor=90, n_genes=n_genes,
                                 cell_types=["Beta"], seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = idc.tl.fit(data, **FIT)
        idc.tl.within_donor_test(data, model, celltype="Beta", verbose=False)
    return data, model


def _solvers(model):
    states = [model.celltypes["Beta"].full, *model.celltypes["Beta"].folds.values()]
    return [s.provenance["execution"]["eigen_solver"] for s in states]


@pytest.mark.parametrize("seed, n_genes", [(0, 600), (1, 600), (2, 800), (3, 800), (4, 1200)])
def test_analysis_matches_full_decomposition(monkeypatch, seed, n_genes):
    new, model = _analysis(seed, n_genes)
    assert {s["method"] for s in _solvers(model)} == {"eigsh"}
    monkeypatch.setattr(backend, "PARTIAL_EIGEN_MIN_GENES", 10**9)
    monkeypatch.setattr(pu, "_fit_population", _population_loop)
    old, old_model = _analysis(seed, n_genes)
    assert {s["reason"] for s in _solvers(old_model)} == {"few_genes"}
    for key in old.varm:  # loadings (Theta) and gene contributions
        assert_close(new.varm[key], old.varm[key])
    assert_close(new.obsm["X_idc"], old.obsm["X_idc"])
    for column in ("idc_score", "idc_score_full"):
        assert_close(new.obs[column], old.obs[column])
        np.testing.assert_array_equal(new.obs[column] >= 0.5, old.obs[column] >= 0.5)  # PU labels
    new_uns, old_uns = new.uns["idc"], old.uns["idc"]
    for table in ("celltype_summary", "donor_burden"):
        pd.testing.assert_frame_equal(new_uns[table], old_uns[table], check_exact=False, rtol=FIT_RTOL, atol=ATOL)
    assert_close([new_uns["de_info"]["Beta"]["delta_factor"]], [old_uns["de_info"]["Beta"]["delta_factor"]])
    _assert_same_de(new_uns["de"], old_uns["de"])


def _assert_same_de(new, old):
    """Same tested genes and calls; nearly all values within DE_RTOL and all within 1e-5.

    The dispersion fits of the DE test stop at steps below 1e-6. When a gene is close to that limit, a change of 1e-15
    in the scores (also from another number of BLAS threads) adds or removes one iteration and moves its values by up
    to about 1e-6 (relative). I2 and the SE of genes fitted in a single donor are rounding residue and not compared.
    """
    for column in ("celltype", "gene", "tested", "n_donors_fit"):
        assert new[column].tolist() == old[column].tolist()
    new, old = new[new.tested], old[old.tested]
    assert len(old) > 100
    for column in ("DL_log2", "DL_SE_log2", "DL_z", "DL_p", "DL_BH", "delta_log2", "v2_log2FC", "v2_BH"):
        a, b = new[column].to_numpy(), old[column].to_numpy()
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=ATOL, err_msg=column)
        if column != "v2_BH":  # one P value can move the adjusted P values of many genes
            assert np.mean(np.abs(a - b) <= ATOL + DE_RTOL * np.abs(b)) > 0.95, column
    for column in ("DL_BH", "v2_BH"):
        np.testing.assert_array_equal(new[column] < 0.05, old[column] < 0.05)


def test_fallback_is_recorded_in_saved_models_and_older_models_load(monkeypatch, tmp_path):
    monkeypatch.setattr(backend, "PARTIAL_EIGEN_MIN_GAP", 0.99)  # every gap counts as close
    data = idc.datasets.make_toy(n_donors_case=3, n_donors_control=3, n_cells_per_donor=60, n_genes=600,
                                 cell_types=["Beta"])
    model = idc.tl.fit(data, **{**FIT, "mode": "full"})
    idc.save(model, tmp_path / "model")
    record, = _solvers(idc.load(tmp_path / "model"))
    assert (record["method"], record["reason"]) == ("eigh", "close_eigenvalues") and 0 < record["relative_gap"] < 0.99

    path = tmp_path / "model" / "celltype_000" / "full.json"
    metadata = json.loads(path.read_text())
    del metadata["provenance"]["execution"]["eigen_solver"]  # as written before the solver was recorded
    path.write_text(json.dumps(metadata))
    older = idc.load(tmp_path / "model")
    np.testing.assert_array_equal(older.predict(data, "Beta"), model.predict(data, "Beta"))
