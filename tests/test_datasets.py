"""idc.datasets.make_toy: structure, determinism, and an end-to-end run of the high-level API on toy data."""
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

import idc

SMALL = dict(n_donors_case=3, n_donors_control=3, n_cells_per_donor=40, n_genes=60)
# end-to-end setting: smaller than the default (about 15 s instead of about 2 min) with a stronger effect
E2E = dict(n_donors_case=6, n_donors_control=6, n_cells_per_donor=150, n_genes=400, de_fraction=0.1, de_log2fc=2.0, seed=0)


def test_default_shape_and_columns():
    a = idc.datasets.make_toy()
    assert a.shape == (16 * 2 * 300, 1000)
    assert sp.issparse(a.X) and a.X.dtype == np.int32 and sp.issparse(a.layers["counts"])
    assert (a.X != a.layers["counts"]).nnz == 0 and a.X.min() >= 0
    assert list(a.obs.columns) == ["donor", "condition", "cell_type", "affected"]
    assert set(a.obs.condition) == {"case", "control"} and set(a.obs.cell_type) == {"Beta", "Alpha"}
    assert a.obs.groupby("condition", observed=True).donor.nunique().to_dict() == {"control": 8, "case": 8}
    assert (a.obs.groupby(["donor", "cell_type"], observed=True).size() == 300).all()
    assert all(re.fullmatch(r"Gene\d{4}", g) for g in a.var_names)
    assert a.var.de.sum() == 50 and (a.var.de_direction == 1).sum() == 25 and (a.var.de_direction == -1).sum() == 25
    assert ((a.var.de_direction != 0) == a.var.de).all()
    # affected cells only in the affected cell type of case donors; each case donor's fraction within (0.1, 0.9)
    assert not a.obs.affected[(a.obs.condition == "control") | (a.obs.cell_type == "Alpha")].any()
    frac = a.obs[(a.obs.condition == "case") & (a.obs.cell_type == "Beta")].groupby("donor", observed=True).affected.mean()
    assert ((frac > 0) & (frac < 1)).all()
    assert set(a.uns["toy"]["affected_fraction_per_donor"]) == set(a.obs.donor)


def test_seed_reproducible_and_sizes():
    a, b, c = idc.datasets.make_toy(**SMALL, seed=3), idc.datasets.make_toy(**SMALL, seed=3), idc.datasets.make_toy(**SMALL, seed=4)
    assert (a.X != b.X).nnz == 0 and a.obs.equals(b.obs) and a.var.equals(b.var)
    assert (a.X != c.X).nnz > 0
    assert a.shape == (6 * 2 * 40, 60)
    one = idc.datasets.make_toy(**SMALL, cell_types=["Beta"], affected_cell_type="Beta")
    assert one.shape == (6 * 40, 60)
    none = idc.datasets.make_toy(**SMALL, affected_cell_type=None)
    assert not none.obs.affected.any()


@pytest.mark.parametrize("kwargs", [dict(n_genes=0), dict(n_donors_case=1.5), dict(affected_cell_type="Delta"),
                                    dict(cell_types=["Beta", "Beta"]), dict(affected_fraction=(0.6, 0.2)), dict(de_fraction=1.5)])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        idc.datasets.make_toy(**{**SMALL, **kwargs})


@pytest.fixture(scope="module")
def fitted():
    a = idc.datasets.make_toy(**E2E)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = idc.tl.fit(a, donor_key="donor", condition_key="condition", case="case", control="control",
                           celltype_key="cell_type", mode="lodo", return_model=True)
    return a, model


def test_toy_end_to_end(fitted):
    a, model = fitted
    s = idc.get.celltype_summary(a).set_index("celltype")
    assert (s.status == "ok").all()
    # the disease cell type separates case from control donors; the control cell type does not
    assert s.loc["Beta", "mwu_p"] < 0.05
    assert s.loc["Alpha", "mwu_p"] > 0.05
    # held-out IDC scores find the affected cells among the case-donor cells of the disease cell type
    m = (a.obs.cell_type == "Beta") & (a.obs.condition == "case")
    assert roc_auc_score(a.obs.affected[m], a.obs.idc_score[m]) > 0.8
    idc.tl.within_donor_test(a, model, celltype="Beta")
    de = idc.get.de_results(a, "Beta"); sig = de[de.DL_BH < 0.05]
    assert len(sig) > 0 and a.var.de.reindex(sig.gene).mean() > 0.8
    for f in (idc.pl.celltype_summary(a), idc.pl.embedding(a, "Beta", color=["idc_score", "condition"], hist=True),
              idc.pl.volcano(a, "Beta"), idc.pl.gene_contributions(a, "Beta")):
        plt.close(f)
    assert len(idc.get.donor_burden(a)) > 0 and len(idc.get.gene_contributions(a, "Beta")) > 0
