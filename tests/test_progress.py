"""Progress lines of idc.tl.fit / idc.tl.within_donor_test (logger "idc") and the fits run in parallel."""
import logging
import re
import warnings

import pytest

import idc
from helpers import assert_close, assert_de_close, tl_adata

FIT = dict(donor_key="donor", condition_key="condition", case="Disease", control="Healthy", celltype_key="celltype",
           return_model=True)


def _fit(**kwargs):
    data = tl_adata()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return data, idc.tl.fit(data, **{**FIT, **kwargs})


def _messages(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "idc"]


@pytest.mark.parametrize("n_jobs", [1, 3])
def test_one_line_per_finished_fit(caplog, n_jobs):
    _fit(n_jobs=n_jobs)
    lines = [m for m in _messages(caplog) if m.startswith("A: fit ")]
    parsed = [re.fullmatch(r"A: fit (\d+)/9 \((.+)\) done in [\d.]+ (?:s|min)", m) for m in lines]
    assert all(parsed) and [int(m[1]) for m in parsed] == list(range(1, 10))
    assert {m[2] for m in parsed} == {"full model"} | {f"held-out donor {g}{i}" for g in "DH" for i in range(4)}
    assert any(re.match(r"C: fit 1/\d+ .* failed in ", m) for m in _messages(caplog))


def test_within_donor_test_lines_and_verbose_false(caplog, capsys):
    data, model = _fit(verbose=False)
    idc.tl.within_donor_test(data, model, celltype="A", verbose=False)
    assert _messages(caplog) == [] and capsys.readouterr().err == ""
    idc.tl.within_donor_test(data, model, celltype="A")
    lines = _messages(caplog)
    assert [re.sub(r" in [\d.]+ s$", "", m) for m in lines[1:]] == [
        *(f"A: leave-gene-out scores {i + 1}/4 (donor D{i}) done" for i in range(4)), "A: DL test done"]


def test_without_logging_configuration_lines_go_to_stderr(monkeypatch, capsys):
    logger = logging.getLogger("idc")
    monkeypatch.setattr(logger, "propagate", False)  # hide pytest's root handlers: no logging configuration
    _fit(mode="full", celltypes=["A"])
    captured = capsys.readouterr()
    assert "A: fit 1/1 (full model) done in" in captured.err and captured.out == ""
    assert logger.handlers == [] and logger.level == logging.NOTSET


def test_n_jobs_gives_the_same_results():
    (a, model_a), (b, model_b) = _fit(n_jobs=1, verbose=False), _fit(n_jobs=4, verbose=False)
    for data, model in ((a, model_a), (b, model_b)):
        idc.tl.within_donor_test(data, model, celltype="A", verbose=False)
    for column in ("idc_score", "idc_score_full"):
        assert_close(b.obs[column], a.obs[column])
    assert b.obs.idc_fold.equals(a.obs.idc_fold) and b.uns["idc"]["folds"].equals(a.uns["idc"]["folds"])
    assert_close(b.obsm["X_idc"], a.obsm["X_idc"])
    for key in a.varm:
        assert_close(b.varm[key], a.varm[key])
    assert_de_close(b.uns["idc"]["de"], a.uns["idc"]["de"])
