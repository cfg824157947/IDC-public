"""idc.pl.density_difference on toy data with a third condition."""
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.colors import TwoSlopeNorm, to_hex
from matplotlib.figure import Figure
from scipy.stats import gaussian_kde

import idc
from idc.pl import _density_grid

KEYS = dict(donor_key="donor", condition_key="condition", case="case", control="control", celltype_key="cell_type")


@pytest.fixture(scope="module")
def fitted():
    data = idc.datasets.make_toy(n_donors_case=5, n_donors_control=4, n_cells_per_donor=80, n_genes=100, cell_types=("Beta",))
    data.obs["condition"] = data.obs.condition.astype(str)
    data.obs.loc[data.obs.donor == "case5", "condition"] = "Pre"
    idc.tl.fit(data, **KEYS, mode="full", verbose=False)
    return data


def _points(fig):
    return np.asarray(min(fig.axes[0].collections, key=lambda c: c.get_zorder()).get_offsets())


def _mappable(fig):
    return fig.axes[1]._colorbar.mappable


def _embedding_coordinates(data, condition):
    """Coordinates drawn by idc.pl.embedding for one condition."""
    ax = idc.pl.embedding(data, "Beta", color="condition").axes[0]
    return np.asarray(next(c for c in ax.collections if c.get_label() == condition).get_offsets())


def test_defaults(fitted, tmp_path):
    fig = idc.pl.density_difference(fitted, "Beta", save=tmp_path / "d.png")
    assert isinstance(fig, Figure) and (tmp_path / "d.png").stat().st_size > 0
    contours = _mappable(fig)
    norm, levels = contours.norm, np.asarray(contours.levels)
    assert isinstance(norm, TwoSlopeNorm) and norm.vcenter == 0 and norm.vmin == -norm.vmax
    assert len(levels) == 31 and levels[0] == norm.vmin and levels[-1] == norm.vmax
    assert contours.get_alpha() == 0.8
    cmap = contours.get_cmap()
    assert cmap.N == 256 and to_hex(cmap(0)) == "#0b0405" and to_hex(cmap(255)) == "#def5e5"  # light: case side
    points = min(fig.axes[0].collections, key=lambda c: c.get_zorder())
    assert to_hex(points.get_facecolor()[0]) == "#ff9a7a"
    assert all(c.get_zorder() > points.get_zorder() for c in fig.axes[0].collections if c is not points)
    assert fig.axes[1].get_ylabel() == "Density difference (case \u2212 control)"
    assert (fig.axes[0].get_xlabel(), fig.axes[0].get_ylabel()) == ("IDC 1", "IDC 2")


def test_same_coordinates_as_embedding_without_other_conditions(fitted):
    case, control = (_embedding_coordinates(fitted, c) for c in ("case", "control"))
    both = np.vstack([case, control])
    points = _points(idc.pl.density_difference(fitted, "Beta", trim=0))
    assert len(points) == 8 * 80
    np.testing.assert_allclose(points, both, rtol=0, atol=1e-12)
    shown = _points(idc.pl.density_difference(fitted, "Beta"))  # default trim: the 1 % of cells at the lowest density
    density = gaussian_kde(both.T)(both.T)
    np.testing.assert_allclose(shown, both[density > np.quantile(density, 0.01)], rtol=0, atol=1e-12)
    assert len(shown) == 633
    pre = _points(idc.pl.density_difference(fitted, "Beta", case="Pre", trim=0))
    np.testing.assert_allclose(pre, np.vstack([_embedding_coordinates(fitted, "Pre"), control]), rtol=0, atol=1e-12)


def test_grid_matches_scipy_kde_and_integrates_to_zero():
    rng = np.random.default_rng(1)
    case, control = rng.normal(size=(300, 2)) + [2, 0], rng.normal(size=(500, 2))
    shown, x, y, difference = _density_grid(case, control, trim=0.0, max_cells=None, random_state=0, gridsize=60)
    assert len(shown) == 800 and difference.shape == (60, 60)
    for i, j in ((0, 0), (10, 50), (45, 20)):
        at = [x[i], y[j]]
        np.testing.assert_allclose(difference[i, j], (gaussian_kde(case.T)(at) - gaussian_kde(control.T)(at))[0], rtol=1e-10)
    assert abs(difference.sum() * (x[1] - x[0]) * (y[1] - y[0])) < 0.02  # both densities integrate to 1
    i, j = np.unravel_index(difference.argmax(), difference.shape)
    assert x[i] > 1 > x[np.unravel_index(difference.argmin(), difference.shape)[0]]  # positive on the case side


def test_max_cells_thins_each_side_reproducibly():
    rng = np.random.default_rng(2)
    case, control = rng.normal(size=(6000, 2)) + [1.5, 0], rng.normal(size=(1000, 2))
    args = dict(trim=0.0, random_state=0, gridsize=40)
    shown, x, y, thin = _density_grid(case, control, max_cells=2000, **args)
    assert len(shown) == 2000 + 1000 and {tuple(p) for p in shown[:2000]} <= {tuple(p) for p in case}
    np.testing.assert_array_equal(shown[2000:], control)
    np.testing.assert_array_equal(thin, _density_grid(case, control, max_cells=2000, **args)[3])
    at = np.vstack([a.ravel() for a in np.meshgrid(x, y, indexing="ij")])
    full = (gaussian_kde(case.T)(at) - gaussian_kde(control.T)(at)).reshape(40, 40)
    assert np.abs(thin - full).max() < 0.25 * np.abs(full).max()  # sampling error of 2,000 of 6,000 cells


def test_options_and_errors(fitted):
    fig = idc.pl.density_difference(fitted, "Beta", vmax=0.01, cmap="mako_r", levels=10, gridsize=50, alpha=0.5,
                                    point_color="black", point_size=3, rotate=False)
    contours = _mappable(fig)
    assert contours.norm.vmax == 0.01 and contours.extend == "both" and len(contours.levels) == 11
    assert contours.get_alpha() == 0.5 and to_hex(contours.get_cmap()(0)) == "#def5e5"
    assert _mappable(idc.pl.density_difference(fitted, "Beta", cmap="coolwarm", gridsize=20)).get_cmap().name == "coolwarm"
    for kwargs, message in ((dict(case="nope"), "0 cells with condition 'nope'"), (dict(case="control"), "must differ"),
                            (dict(trim=1), "trim"), (dict(max_cells=2), "max_cells"), (dict(vmax=0), "vmax"),
                            (dict(gridsize=1), "gridsize")):
        with pytest.raises(ValueError, match=message):
            idc.pl.density_difference(fitted, "Beta", **kwargs)
    with pytest.raises(KeyError, match="not fitted"):
        idc.pl.density_difference(fitted, "Delta")
    with pytest.raises(ValueError, match="line or a point"):
        _density_grid(np.ones((5, 2)), np.zeros((5, 2)), trim=0, max_cells=None, random_state=0, gridsize=5)


def test_mako_table_and_no_seaborn_import():
    from idc._mako import MAKO

    assert np.shape(MAKO) == (256, 3) and np.min(MAKO) >= 0 and np.max(MAKO) <= 1
    code = "import sys; sys.modules['seaborn'] = None; import idc, idc._mako"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(Path(idc.__file__).parents[1])})
