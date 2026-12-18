"""within_donor_dl.core: defaults reproduce the pre-parameterization output; the keyword conditions take effect.

``data/dl_core_baseline.json`` was written by the unmodified ``core`` (before the DL conditions became keyword
arguments) on ``helpers.heldout_dl_inputs()``; it holds all four returned objects.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from helpers import heldout_dl_inputs
from idc.within_donor_dl import K, core, within_donor_test

BASELINE = Path(__file__).parent / "data" / "dl_core_baseline.json"
# Relative tolerance for every floating-point value (table columns, slopes, score ranges, delta factor).
# It only absorbs floating-point drift between numerical environments (numpy/BLAS versions): the held-out cell scores
# can differ in the last bit (about 2e-16), which grows to about 1e-9 relative in very small P values and about 1e-10
# in some effect sizes (observed with numpy 1.26 vs 2.5). A change in the computation itself moves values by far more
# than 1e-8. Integer and string values and the positions of NaN are compared exactly.
RTOL = 1e-8


@pytest.fixture(scope="module")
def inputs():
    return heldout_dl_inputs()


def _run(inputs, **kwargs):
    C, donor, score, genes, lg = inputs
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return core(C, donor, score, genes, lg, **kwargs)


def _floats(actual, expected):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))  # NaN positions: exact
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0, equal_nan=True)


def _same_values(actual, expected):
    """Nested dict/list equality: floats within RTOL, everything else (int, str, bool, None) exact."""
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            _same_values(actual[key], expected[key])
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _same_values(a, e)
    elif isinstance(expected, float):
        assert isinstance(actual, float)
        _floats(actual, expected)
    else:
        assert type(actual) is type(expected) and actual == expected


def test_default_call_matches_saved_pre_change_output(inputs):
    C, donor, score, genes, lg = inputs
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        table, slopes, ranges, info = within_donor_test(C, donor, score, genes, lg)  # unchanged positional call
    base = json.loads(BASELINE.read_text())

    bt = base["table"]
    assert list(table.index) == bt["index"]
    assert list(table.columns) == list(bt["columns"])
    for column, values in bt["columns"].items():
        if column == "tested":
            assert table[column].tolist() == values
        elif column == "n_donors_fit":
            assert table[column].astype(int).tolist() == values
        else:
            _floats(table[column], values)

    for frame, key in ((slopes, "donor_slopes_log2"), (ranges, "score_ranges")):
        assert list(map(str, frame.columns)) == base[key]["columns"]
        assert list(frame.index) == bt["index"]
        _floats(frame.to_numpy(), base[key]["values"])

    bi = base["info"]
    assert set(info) == set(bi)
    assert list(map(str, info["donors"])) == bi["donors"]
    assert info["n_donors"] == bi["n_donors"]
    _floats(info["delta_factor"], bi["delta_factor"])
    v2 = json.loads(json.dumps(info["v2_info"], default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    v2["donors"] = list(map(str, info["v2_info"]["donors"]))
    _same_values(v2, bi["v2_info"])


def test_explicit_defaults_equal_implicit_defaults(inputs):
    implicit = _run(inputs)
    explicit = _run(inputs, n_bins=K, threshold=0.5, min_cells_per_state=20, min_total=3, min_samples_nonzero=2, min_donors=2)
    pd.testing.assert_frame_equal(implicit[0], explicit[0])
    pd.testing.assert_frame_equal(implicit[1], explicit[1])
    pd.testing.assert_frame_equal(implicit[2], explicit[2])
    assert K == 6


def test_min_cells_per_state_reduces_donors(inputs):
    C, donor, score, genes, lg = inputs
    # keep only 25 cells above 0.5 in donor D0; the other donors keep 60 on each side
    above = np.flatnonzero((donor == "D0") & (score > 0.5))
    keep = np.ones(len(donor), bool)
    keep[above[25:]] = False
    lg_kept = {d: obj.take(np.flatnonzero(keep[donor == d])) for d, obj in lg.items()}
    reduced = (C[keep], donor[keep], score[keep], genes, lg_kept)
    assert _run(reduced)[3]["n_donors"] == 4
    info = _run(reduced, min_cells_per_state=30)[3]
    assert info["n_donors"] == 3 and "D0" not in map(str, info["donors"])


def test_donor_fit_and_min_donor_rules_are_used(inputs):
    base = _run(inputs)[0]
    strict_fit = _run(inputs, min_total=50)[0]
    assert (strict_fit.n_donors_fit <= base.n_donors_fit).all()
    assert (strict_fit.n_donors_fit < base.n_donors_fit).any()
    assert base.tested.sum() > 0
    assert _run(inputs, min_donors=5)[0].tested.sum() == 0
    loose = _run(inputs, min_donors=1)[0]
    assert loose.tested.sum() > base.tested.sum()


def test_n_bins_changes_binning_and_rejects_two(inputs):
    table, _, _, info = _run(inputs, n_bins=4)
    assert info["v2_info"]["n_bins"] == 4
    assert not np.allclose(table.DL_log2, _run(inputs)[0].DL_log2, equal_nan=True)
    with pytest.raises(ValueError):
        _run(inputs, n_bins=2)
