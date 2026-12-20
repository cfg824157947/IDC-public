"""idc.pl draws with the Agg backend; the high-level quickstart and the low-level examples run to the end."""
import importlib.util
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure

import idc
from helpers import assert_close, tl_adata

KEYS = dict(donor_key="donor", condition_key="condition", case="Disease", control="Healthy", celltype_key="celltype")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def fitted():
    data = tl_adata()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = idc.tl.fit(data, **KEYS, return_model=True)
        idc.tl.within_donor_test(data, model, celltype="A")
    return data


def _scatter_panels(fig):
    return [ax for ax in fig.axes if ax.get_xlabel() == "IDC 1"]


def test_celltype_summary_box_panels_and_skipped_note(fitted, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = idc.pl.celltype_summary(fitted, save=tmp_path / "s.png")
    assert isinstance(fig, Figure) and (tmp_path / "s.png").stat().st_size > 0
    assert len(fig.axes) == 2  # A and B; C was skipped
    titles = [ax.get_title() for ax in fig.axes]
    assert titles[0].startswith("A\nAUROC = 1.00, P = 0.014") and titles[1].startswith("B\n")
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["Healthy", "Pre", "Disease"]
    assert fig.axes[0].get_ylabel() == "Donor burden (held-out)"
    assert any("C: skipped" in t.get_text() for t in fig.texts)


def test_celltype_summary_auroc_overview_and_threshold(fitted):
    fig = idc.pl.celltype_summary(fitted, max_box_celltypes=1)  # 2 fitted types > 1 -> overview
    ax = fig.axes[0]
    assert ax.get_xlabel() == "AUROC (held-out burden)"
    assert [t.get_text() for t in ax.get_yticklabels()] == ["A", "B", "C (skipped)"]
    assert len(fig.axes) == 2  # plot + colorbar
    assert len(idc.pl.celltype_summary(fitted, kind="box", celltypes=["A"]).axes) == 1


def test_celltype_summary_full_scores_warn(fitted):
    with pytest.warns(UserWarning, match="full-model scores"):
        fig = idc.pl.celltype_summary(fitted, score="full")
    assert fig.axes[0].get_ylabel() == "Donor burden (full)"


def test_embedding_panels_colors_and_requirements(fitted, tmp_path):
    fig = idc.pl.embedding(fitted, "A", color=["idc_score", "condition", "gene0", "donor"], hist=True,
                           save=tmp_path / "e.png")
    panels = _scatter_panels(fig)
    assert len(panels) == 4 and all(ax.get_ylabel() == "IDC 2" for ax in panels)
    assert [ax.get_title() for ax in panels] == ["idc_score", "condition", "gene0", "donor"]
    assert any(ax.get_xlabel() == "idc_score" for ax in fig.axes)  # histogram panel
    assert "axes specific to this cell type" in fig._suptitle.get_text()
    n_a = idc.get.subset(fitted, "A").n_obs
    assert panels[0].collections[0].get_offsets().shape[0] == n_a
    small = idc.pl.embedding(fitted, "A", max_cells=50, random_state=1)
    assert _scatter_panels(small)[0].collections[0].get_offsets().shape[0] == 50
    with pytest.raises(TypeError):
        idc.pl.embedding(fitted)  # cell type is required
    with pytest.raises(ValueError, match="celltype is required"):
        idc.pl.embedding(fitted, None)
    with pytest.raises(KeyError, match="was not fitted"):
        idc.pl.embedding(fitted, "C")
    with pytest.raises(KeyError, match="neither an obs column nor a gene"):
        idc.pl.embedding(fitted, "A", color="nope")


def test_embedding_rotation_is_centred_svd(fitted):
    fig = idc.pl.embedding(fitted, "A", rotate=True)
    xy = _scatter_panels(fig)[0].collections[0].get_offsets()
    np.testing.assert_allclose(np.asarray(xy).mean(axis=0), 0, atol=1e-10)
    cov = np.cov(np.asarray(xy).T)
    assert abs(cov[0, 1]) < 1e-10 and cov[0, 0] >= cov[1, 1]
    raw = idc.pl.embedding(fitted, "A", rotate=False)
    order = np.argsort(idc.get.subset(fitted, "A").obs.idc_score.to_numpy(), kind="stable")
    np.testing.assert_array_equal(np.asarray(_scatter_panels(raw)[0].collections[0].get_offsets()),
                                  idc.get.subset(fitted, "A").obsm["X_idc"][order, :2])


def test_volcano_and_gene_contributions(fitted, tmp_path):
    fig = idc.pl.volcano(fitted, "A", n_label=5, save=tmp_path / "v.png")
    ax = fig.axes[0]
    assert ax.get_xlabel() == "delta_log2" and ax.get_ylabel() == "-log10(DL_BH)"
    assert len(ax.texts) == 5
    tested = idc.get.de_results(fitted, "A")
    assert sum(c.get_offsets().shape[0] for c in ax.collections) == len(tested)
    fig = idc.pl.gene_contributions(fitted, "A", n_top=7, save=tmp_path / "g.png")
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels == list(idc.get.gene_contributions(fitted, "A", n_top=7).gene)  # largest first (drawn on top)
    ticks = fig.axes[0].get_yticks()
    assert ticks[0] == max(ticks)
    assert fig.axes[0].get_xlabel() == "Gene contribution score"


def _load_example(name):
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quickstart_runs_to_the_end(tmp_path):
    quickstart = _load_example("quickstart")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adata, model = quickstart.main(tmp_path / "qs")
    # the quickstart itself raises no warnings (dependencies, e.g. old anndata/pandas pairs, may emit their own)
    package = Path(idc.__file__).parent
    ours = [w for w in caught if issubclass(w.category, UserWarning) or Path(w.filename).is_relative_to(package)
            or Path(w.filename).is_relative_to(EXAMPLES)]
    assert not ours, [str(w.message) for w in ours]
    written = {p.name for p in (tmp_path / "qs").iterdir()}
    assert {"celltype_summary.png", "embedding_Neuron.png", "volcano_Neuron.png", "gene_contributions_Neuron.png",
            "celltype_summary.tsv", "de_Neuron.tsv", "model", "quickstart.h5ad"} <= written
    loaded = idc.load(tmp_path / "qs" / "model")
    neuron = adata[adata.obs.celltype == "Neuron"]
    assert_close(loaded.predict(neuron, "Neuron"), neuron.obs.idc_score_full.to_numpy())
    assert (idc.get.celltype_summary(adata).status == "ok").all()


def test_lowlevel_examples_still_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    _load_example("quickstart_lowlevel").main()
    _load_example("heldout_de").main()
    assert (tmp_path / "example_output" / "quickstart_lowlevel" / "cell_scores.tsv").exists()
    assert (tmp_path / "example_output" / "heldout_de" / "genes.tsv").exists()
