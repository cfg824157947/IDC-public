"""High-level IDC tools (``idc.tl``): per-cell-type fitting with donor-held-out scores.

Only composes the low-level functions (``fit_idc``, ``transform_cells``, ``fit_pu``, ``predict_pu``, ``score_genes``,
``compact_state_from_fits``); it does not change them.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
import re
import time
from typing import Any, Literal, Sequence
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from ._progress import StepCounter, duration, progress_logging
from .api import IDCAPIError, fit_idc, transform_cells
from .association import AssociationError
from .compact_state import compact_state_from_fits
from .config import IDCConfig, PUSupportConfig
from .gene_score import GeneScoreError, score_genes
from .model import EXECUTION_MODE, NORMALIZE_CHOICES, CelltypeModel, IDCModel, normalize_counts, software_versions
from .projection import ProjectionError
from .pu import PUError, PUFitStatus, fit_pu, predict_pu

__all__ = ["fit", "within_donor_test", "DEFAULT_EXCLUDE", "ALL_CELLTYPES"]

DEFAULT_EXCLUDE = r"^(MT-.*|RP[LS]\d+[ALXY]{0,2}\d*)$"
ALL_CELLTYPES = "all"
_LOW_LEVEL_ERRORS = (IDCAPIError, AssociationError, ProjectionError, PUError, GeneScoreError)
_ROLE_CATEGORIES = ["train", "heldout_condition", "not_target"]


class _FitFailure(Exception):
    """A cell type (or one of its folds) could not be fitted; carries the reason recorded in celltype_summary."""

    def __init__(self, reason: str, pu_status: str | None = None):
        super().__init__(reason)
        self.reason, self.pu_status = reason, pu_status


@dataclass
class _Trained:
    idc_fit: Any
    pu_fit: Any
    genes: list[str]


# ----------------------------------------------------------------------------------------------------- public entry point
def fit(adata, *, donor_key: str, condition_key: str, case: str, control: str, celltype_key: str | None,
        celltypes: Sequence[str] | None = None, normalize: Literal["none", "log1p_cp10k"] = "none",
        exclude_genes: str | Sequence[str] | None = DEFAULT_EXCLUDE, min_cpm: float | None = 1.0,
        layer: str = "counts", mode: Literal["lodo", "kfold", "full"] = "lodo", n_splits: int = 5,
        pu_max_iter: int | None = None, pu_support: dict[str, int] | None = None,
        config: IDCConfig | dict | None = None, n_jobs: int = 1, return_model: bool = False, copy: bool = False,
        verbose: bool = True):
    """Fit IDC per cell type and write donor-held-out cell scores, embeddings and gene loadings into ``adata``.

    Parameters
    ----------
    adata
        AnnData with all cells; raw integer counts in ``adata.layers[layer]``.
    donor_key, condition_key
        ``obs`` columns with donor IDs and diagnosis.
    case, control
        Values of ``condition_key`` for the disease and control groups. Cells with any other condition (e.g. a
        prodromal group) are not used for training; they are scored by every fold model (mean) and the full model
        (``idc_role="heldout_condition"``).
    celltype_key, celltypes
        ``obs`` column of cell types (``None``: all cells form one cell type named ``"all"``) and the cell types to
        fit (``None``: all). Each cell type gets its own model, so embedding axes are not comparable across cell types.
    normalize
        ``"none"`` (default): fit on raw counts (the manuscript real-data setting). ``"log1p_cp10k"``:
        log1p(1e4 * count / cell total) (the manuscript simulation setting). The low-level functions always receive
        the normalized values with ``upstream_transform="identity"``.
    exclude_genes
        Regular expression (matched with ``re.search``) or list of gene names excluded from fitting. The default
        drops mitochondrial ``MT-`` and cytosolic ``RPL``/``RPS`` genes. Note: the low-level default excludes nothing.
    min_cpm
        Keep genes whose mean donor-pseudobulk CPM over the training donors (raw counts, donors equally weighted)
        is greater than ``min_cpm``. Computed per fold from training donors only. ``None``: no threshold.
    layer
        Layer with raw counts (default ``"counts"``).
    mode, n_splits
        ``"lodo"``: one fold per case/control donor (every fold must still meet the PU support conditions, by default
        at least 3 donors per group among the training donors, so LODO needs in practice at least 4 case and 4 control
        donors); ``"kfold"``: ``GroupKFold(n_splits)`` over case/control cells
        grouped by donor (no shuffling); ``"full"``: no folds, ``idc_score`` equals ``idc_score_full``. The full model
        (all case/control donors) is always fitted and gives ``idc_score_full``, ``obsm["X_idc"]`` and ``varm``.
    pu_max_iter, pu_support
        Override ``config.pu.max_iter`` and keys of ``config.pu.support`` (``minimum_donors_per_class``,
        ``minimum_cells_per_donor``, ``minimum_cells_per_class``, ``minimum_positives_per_case_donor``).
    config
        ``IDCConfig`` or mapping for ``IDCConfig.from_mapping``. The ``data`` section is set by this function; values
        also given through individual arguments are overridden by them with a warning.
    n_jobs
        Number of fits (folds and full model) of a cell type run at the same time, in threads. One fit already uses
        all cores through BLAS, so values above 1 rarely help; each parallel fit needs about ``60 * n_genes**2`` bytes.
        Limit the BLAS threads (``threadpoolctl.threadpool_limits``) to cores / ``n_jobs`` when using more than 1.
    verbose
        Log one line per finished fit (``INFO``, logger ``"idc"``). Without a logging configuration the lines go to
        ``sys.stderr``. ``False``: no progress lines (warnings are still issued).
    return_model, copy
        Return the fitted :class:`idc.model.IDCModel` (for ``idc.save``) and/or write into a copy of ``adata``.

    Writes
    ------
    ``obs``: ``idc_score``, ``idc_score_full``, ``idc_fold``, ``idc_role``; ``obsm["X_idc"]`` (full-model cell scores,
    the PU input coordinates); ``varm``: ``idc_loading_1``, ``idc_loading_2`` (Theta), ``idc_contribution``
    (``score_genes(...).component_magnitude_gene_score``); ``uns["idc"]``: ``params`` and ``config`` (JSON strings; read them with
    ``idc.get.params`` / ``idc.get.config``), ``version``,
    ``score_mode``, ``celltype_summary``, ``donor_burden``, ``folds``. Cell types that fail (PU support not met,
    PU FAILED, or a low-level error in any fold) are skipped with a warning and recorded in ``celltype_summary``.

    Returns
    -------
    ``None``; the copy if ``copy``; the model if ``return_model``; ``(copy, model)`` if both.
    """
    params = dict(donor_key=donor_key, condition_key=condition_key, case=case, control=control,
                  celltype_key=celltype_key, celltypes=None if celltypes is None else [str(c) for c in celltypes],
                  normalize=normalize, exclude_genes=exclude_genes if exclude_genes is None or isinstance(exclude_genes, str)
                  else [str(g) for g in exclude_genes], min_cpm=min_cpm, layer=layer, mode=mode, n_splits=n_splits,
                  pu_max_iter=pu_max_iter, pu_support=None if pu_support is None else dict(pu_support),
                  config=_config_record(config), n_jobs=n_jobs, return_model=return_model, copy=copy, verbose=verbose)
    _check_arguments(adata, params)
    cfg = _resolve_config(config, params)
    target = adata.copy() if copy else adata

    obs = adata.obs
    donor_all = _required_column(obs, donor_key, "donor_key")
    condition_all = _required_column(obs, condition_key, "condition_key")
    present = set(condition_all)
    for label, value in (("case", case), ("control", control)):
        if str(value) not in present:
            raise ValueError(f"{label} value {value!r} is not in obs[{condition_key!r}]")
    if celltype_key is None:
        celltype_all = np.full(adata.n_obs, ALL_CELLTYPES, dtype=object)
    else:
        celltype_all = _required_column(obs, celltype_key, "celltype_key")
    names = list(dict.fromkeys(sorted(set(celltype_all)))) if celltypes is None or celltype_key is None else params["celltypes"]
    missing = [c for c in names if c not in set(celltype_all)]
    if missing:
        raise ValueError(f"celltypes not found in obs[{celltype_key!r}]: {missing}")
    _check_one_condition_per_donor(donor_all, condition_all)

    counts = sp.csr_matrix(adata.layers[layer])
    genes_all = np.asarray(adata.var_names.astype(str))
    excluded = _excluded_mask(genes_all, exclude_genes)

    n, k = adata.n_obs, cfg.method.n_components
    out_score = np.full(n, np.nan); out_full = np.full(n, np.nan); out_fold = pd.array([pd.NA] * n, dtype="Int64")
    out_role = np.full(n, "not_target", dtype=object); out_x = np.full((n, k), np.nan)
    loadings = [pd.DataFrame(np.nan, index=adata.var_names, columns=pd.Index(names, dtype=object)) for _ in range(k)]
    contribution = pd.DataFrame(np.nan, index=adata.var_names, columns=pd.Index(names, dtype=object))
    summary_rows, burden_rows, fold_rows = [], [], []
    model = IDCModel(params=params, config=cfg.to_dict(), version=software_versions(), score_mode=mode)

    for name in names:
        rows = np.flatnonzero(celltype_all == name)
        donors, conds = donor_all[rows], condition_all[rows]
        labelled = (conds == str(case)) | (conds == str(control))
        row = dict(celltype=name, n_donors_case=len(set(donors[conds == str(case)])),
                   n_donors_control=len(set(donors[conds == str(control)])),
                   n_donors_heldout_condition=len(set(donors[~labelled])), n_cells=int(len(rows)), score_mode=mode)
        try:
            with progress_logging(verbose) as log:
                result = _fit_celltype(name, counts[rows], donors, conds, labelled, genes_all, excluded,
                                       adata.obs_names[rows], cfg, params, n_jobs, log)
        except _FitFailure as failure:
            warnings.warn(f"IDC: cell type {name!r} skipped: {failure.reason}", stacklevel=2)
            summary_rows.append({**row, "status": "failed", "reason": failure.reason, "n_genes": 0,
                                 "auroc": np.nan, "mwu_U": np.nan, "mwu_p": np.nan, "test": "",
                                 "pu_status": failure.pu_status or ""})
            continue

        out_score[rows] = result["score"]; out_full[rows] = result["score_full"]; out_x[rows] = result["embedding"]
        out_role[rows] = np.where(labelled, "train", "heldout_condition")
        fold_of = result["fold_of_cell"]
        out_fold[rows] = pd.array([pd.NA if f < 0 else int(f) for f in fold_of], dtype="Int64")
        gi = pd.Index(genes_all).get_indexer(result["genes"])
        for j in range(k):
            loadings[j].iloc[gi, loadings[j].columns.get_loc(name)] = result["theta"][:, j]
        if result["contribution"] is not None:
            contribution.iloc[gi, contribution.columns.get_loc(name)] = result["contribution"]

        burden = _donor_burden(name, donors, conds, labelled, result["score"], result["score_full"])
        burden_rows.append(burden)
        auroc, U, p, test = _burden_test(burden, str(case), str(control))
        summary_rows.append({**row, "status": "ok", "reason": "", "n_genes": int(len(result["genes"])), "auroc": auroc,
                             "mwu_U": U, "mwu_p": p, "test": test, "pu_status": result["pu_status"]})
        for f, held in result["fold_donors"].items():
            for d in held:
                fold_rows.append({"celltype": name, "fold": int(f), "donor": d,
                                  "condition": str(conds[np.flatnonzero(donors == d)[0]])})
        model.celltypes[name] = result["model"]

    target.obs["idc_score"] = out_score
    target.obs["idc_score_full"] = out_full
    target.obs["idc_fold"] = out_fold
    target.obs["idc_role"] = pd.Categorical(out_role, categories=_ROLE_CATEGORIES)
    target.obsm["X_idc"] = out_x
    for j in range(k):
        target.varm[f"idc_loading_{j + 1}"] = loadings[j]
    target.varm["idc_contribution"] = contribution
    summary_cols = ["celltype", "status", "reason", "n_donors_case", "n_donors_control", "n_donors_heldout_condition",
                    "n_cells", "n_genes", "auroc", "mwu_U", "mwu_p", "test", "score_mode", "pu_status"]
    burden_cols = ["celltype", "donor", "condition", "role", "n_cells", "burden", "burden_full"]
    target.uns["idc"] = {
        "params": _to_json(params), "config": _to_json(cfg.to_dict()), "version": model.version, "score_mode": mode,
        "celltype_summary": pd.DataFrame(summary_rows, columns=summary_cols),
        "donor_burden": (pd.concat(burden_rows, ignore_index=True) if burden_rows
                         else pd.DataFrame(columns=burden_cols)),
        "folds": pd.DataFrame(fold_rows, columns=["celltype", "fold", "donor", "condition"]),
    }
    if return_model and copy:
        return target, model
    if return_model:
        return model
    return target if copy else None


# ------------------------------------------------------------------------------------------------------ per cell type
def _fit_celltype(name, counts, donors, conds, labelled, genes_all, excluded, cell_names, cfg, params, n_jobs, log):
    start = time.perf_counter()
    mode = params["mode"]
    keys = (params["donor_key"], params["condition_key"])
    for label in ("case", "control"):
        if not np.any(conds == str(params[label])):
            raise _FitFailure(f"no {label} cells")
    norm = normalize_counts(counts, params["normalize"])
    lab_rows = np.flatnonzero(labelled)
    folds = _make_folds(donors, lab_rows, mode, params["n_splits"])

    jobs = [("full", lab_rows)] + [(f, np.setdiff1d(lab_rows, held)) for f, held in folds.items()]
    plural = "" if len(jobs) == 1 else "s"
    log(f"{name}: {len(donors)} cells, {len(set(donors[lab_rows]))} case/control donors; {len(jobs)} fit{plural} "
        f"(full model{f' + {len(folds)} folds' if folds else ''}), n_jobs={n_jobs}")
    counter = StepCounter(log, name, "fit", len(jobs))

    def run(job):
        fold, train_rows = job
        fit_start = time.perf_counter()
        outcome = _attempt(lambda rows: _train(counts, norm, donors, conds, rows, genes_all, excluded, cell_names, cfg,
                                               params), train_rows)
        counter.finished("full model" if fold == "full" else _held_out_label(donors[folds[fold]]), fit_start,
                         "failed" if isinstance(outcome, _FitFailure) else "done")
        return outcome

    if n_jobs > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            outcomes = list(pool.map(run, jobs))
    else:
        outcomes = [run(job) for job in jobs]
    failures = [(f, o) for (f, _), o in zip(jobs, outcomes) if isinstance(o, _FitFailure)]
    if failures:
        reason = "; ".join(f"{'full model' if f == 'full' else f'fold {f}'}: {o.reason}" for f, o in failures)
        raise _FitFailure(reason, pu_status=failures[0][1].pu_status)
    trained = {f: o for (f, _), o in zip(jobs, outcomes)}

    all_rows = np.arange(len(donors))
    full = trained["full"]
    full_scores = transform_cells(full.idc_fit, _low_level_data(norm, donors, conds, all_rows, full.genes, genes_all,
                                                                 cell_names, keys), config=cfg)
    score_full = _probabilities(full.pu_fit, full_scores)
    fold_of_cell = np.full(len(donors), -1)
    if mode == "full":
        score = score_full.copy()
    else:
        score = np.full(len(donors), np.nan)
        other = np.flatnonzero(~labelled)
        other_sum = np.zeros(len(other))
        for f, held in folds.items():
            t = trained[f]
            score[held] = _predict(t, norm, donors, conds, held, genes_all, cell_names, cfg, keys)
            fold_of_cell[held] = f
            if len(other):
                other_sum += _predict(t, norm, donors, conds, other, genes_all, cell_names, cfg, keys)
        if len(other):
            score[other] = other_sum / len(folds)

    gene_scores = score_genes(full.idc_fit, full.pu_fit, config=cfg)
    model = CelltypeModel(celltype=str(name), full=compact_state_from_fits(full.idc_fit, full.pu_fit),
                          folds={f: compact_state_from_fits(trained[f].idc_fit, trained[f].pu_fit) for f in folds},
                          fold_donors={f: tuple(sorted(set(donors[held]))) for f, held in folds.items()})
    log(f"{name}: finished in {duration(time.perf_counter() - start)}")
    return {"score": score, "score_full": score_full, "fold_of_cell": fold_of_cell,
            "embedding": np.asarray(full_scores.cell_score, dtype=np.float64),
            "genes": list(full.idc_fit.gene_names), "theta": np.asarray(full.idc_fit.gene_theta, dtype=np.float64),
            "contribution": gene_scores.component_magnitude_gene_score,
            "pu_status": full.pu_fit.status.value, "fold_donors": model.fold_donors,
            "model": model}


def _held_out_label(held_donors) -> str:
    names = sorted(set(held_donors))
    shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
    return f"held-out donor{'' if len(names) == 1 else 's'} {shown}"


def _without_gene_matrices(idc_fit):
    """Drop the dense genes x genes matrices (three per fit); nothing after training reads them.

    Keeping them for every fold needs 24 * n_genes**2 bytes per fit, e.g. 3 GB for 11,500 genes.
    """
    empty = np.empty((0, 0))
    association = replace(idc_fit.association_fit, control_association=empty, case_association=empty, contrast=empty)
    return replace(idc_fit, association_fit=association)


def _attempt(train, rows):
    try:
        return train(rows)
    except _FitFailure as failure:
        return failure


def _train(counts, norm, donors, conds, rows, genes_all, excluded, cell_names, cfg, params) -> _Trained:
    """Select genes on the training donors, then fit_idc -> transform_cells -> fit_pu on ``rows`` (case/control cells)."""
    keep = ~excluded
    if params["min_cpm"] is not None:
        keep &= _mean_donor_cpm(counts[rows], donors[rows]) > params["min_cpm"]
    genes = list(genes_all[keep])
    if not genes:
        raise _FitFailure("no genes pass min_cpm and exclude_genes")
    data = _low_level_data(norm, donors, conds, rows, genes, genes_all, cell_names, (params["donor_key"], params["condition_key"]))
    try:
        idc_fit = fit_idc(data, sample_key=params["donor_key"], condition_key=params["condition_key"], config=cfg,
                          execution_mode=EXECUTION_MODE)
        idc_fit = _without_gene_matrices(idc_fit)
        scores = transform_cells(idc_fit, data, config=cfg)
        pu_fit = fit_pu(scores, sample_key=params["donor_key"], condition_key=params["condition_key"], config=cfg)
    except _LOW_LEVEL_ERRORS as exc:
        raise _FitFailure(f"{type(exc).__name__}: {exc}") from exc
    if pu_fit.status is PUFitStatus.FAILED:
        detail = f" {pu_fit.failure_diagnostics}" if pu_fit.failure_diagnostics else ""
        status = pu_fit.failure_status.value if pu_fit.failure_status is not None else "FAILED"
        raise _FitFailure(f"PU FAILED ({status}): {pu_fit.failure_message}{detail}", pu_status="FAILED")
    return _Trained(idc_fit, pu_fit, genes)


def _predict(trained: _Trained, norm, donors, conds, rows, genes_all, cell_names, cfg, keys) -> np.ndarray:
    data = _low_level_data(norm, donors, conds, rows, trained.genes, genes_all, cell_names, keys)
    return _probabilities(trained.pu_fit, transform_cells(trained.idc_fit, data, config=cfg))


def _probabilities(pu_fit, scores) -> np.ndarray:
    return np.asarray(predict_pu(pu_fit, scores).disease_like_probability, dtype=np.float64)


def _low_level_data(norm, donors, conds, rows, genes, genes_all, cell_names, keys):
    """AnnData given to the low-level functions: normalized values in X (identity transform), selected genes only."""
    import anndata as ad

    gi = pd.Index(genes_all).get_indexer(genes)
    obs = pd.DataFrame({keys[0]: donors[rows], keys[1]: conds[rows]},
                       index=pd.Index(np.asarray(cell_names)[rows].astype(str)))
    return ad.AnnData(sp.csr_matrix(norm[rows][:, gi]), obs=obs, var=pd.DataFrame(index=pd.Index(list(genes))))


def _mean_donor_cpm(counts, donors) -> np.ndarray:
    """Mean over donors (equal weight) of the donor-pseudobulk CPM of each gene, from raw counts."""
    uniq, inv = np.unique(donors, return_inverse=True)
    indicator = sp.csr_matrix((np.ones(len(donors)), (inv, np.arange(len(donors)))), shape=(len(uniq), len(donors)))
    pseudo = np.asarray((indicator @ sp.csr_matrix(counts, dtype=np.float64)).todense())
    totals = pseudo.sum(axis=1, keepdims=True)
    cpm = np.divide(pseudo * 1e6, totals, out=np.zeros_like(pseudo), where=totals > 0)
    return cpm.mean(axis=0)


def _make_folds(donors, lab_rows, mode, n_splits) -> dict[int, np.ndarray]:
    """Held-out case/control cell rows per fold."""
    if mode == "full":
        return {}
    if mode == "lodo":
        return {f: lab_rows[donors[lab_rows] == d] for f, d in enumerate(sorted(set(donors[lab_rows])))}
    from sklearn.model_selection import GroupKFold

    n_groups = len(set(donors[lab_rows]))
    if n_groups < n_splits:
        raise _FitFailure(f"kfold needs at least n_splits={n_splits} case/control donors, found {n_groups}")
    split = GroupKFold(n_splits=n_splits).split(np.zeros((len(lab_rows), 1)), groups=donors[lab_rows])
    return {f: lab_rows[test] for f, (_, test) in enumerate(split)}


def _donor_burden(name, donors, conds, labelled, score, score_full) -> pd.DataFrame:
    frame = pd.DataFrame({"donor": donors, "condition": conds, "role": np.where(labelled, "train", "heldout_condition"),
                          "score": score, "score_full": score_full})
    g = frame.groupby(["donor", "condition", "role"], sort=True, observed=True)
    out = g.agg(n_cells=("score", "size"), burden=("score", "mean"), burden_full=("score_full", "mean")).reset_index()
    out.insert(0, "celltype", name)
    out["n_cells"] = out["n_cells"].astype(np.int64)
    return out[["celltype", "donor", "condition", "role", "n_cells", "burden", "burden_full"]]


def _burden_test(burden: pd.DataFrame, case: str, control: str):
    """AUROC and one-sided (case > control) Mann-Whitney U on held-out donor burden; exact when there are no ties."""
    x = burden.loc[burden.condition == case, "burden"].to_numpy(float)
    y = burden.loc[burden.condition == control, "burden"].to_numpy(float)
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan, np.nan, ""
    ties = len(np.unique(np.concatenate([x, y]))) < len(x) + len(y)
    method = "asymptotic" if ties else "exact"
    res = stats.mannwhitneyu(x, y, alternative="greater", method=method)
    return float(res.statistic / (len(x) * len(y))), float(res.statistic), float(res.pvalue), f"mannwhitneyu_{method}_greater"


# ------------------------------------------------------------------------------------------------- inputs and config
def _check_arguments(adata, params) -> None:
    if params["normalize"] not in NORMALIZE_CHOICES:
        raise ValueError(f"normalize must be one of {NORMALIZE_CHOICES}")
    if params["mode"] not in ("lodo", "kfold", "full"):
        raise ValueError("mode must be 'lodo', 'kfold' or 'full'")
    if params["mode"] == "kfold" and (not isinstance(params["n_splits"], int) or params["n_splits"] < 2):
        raise ValueError("n_splits must be an integer >= 2")
    if params["donor_key"] == params["condition_key"]:
        raise ValueError("donor_key and condition_key must differ")
    if str(params["case"]) == str(params["control"]):
        raise ValueError("case and control must differ")
    if not isinstance(params["n_jobs"], int) or params["n_jobs"] < 1:
        raise ValueError("n_jobs must be a positive integer")
    if params["min_cpm"] is not None and params["min_cpm"] < 0:
        raise ValueError("min_cpm must be >= 0 or None")
    layer = params["layer"]
    if layer not in adata.layers:
        raise KeyError(f"adata.layers[{layer!r}] with raw counts is required")
    m = adata.layers[layer]
    values = m.data if sp.issparse(m) else np.asarray(m)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"adata.layers[{layer!r}] contains non-finite values")
    if np.any(values < 0):
        raise ValueError(f"adata.layers[{layer!r}] contains negative values; raw counts are required")
    if np.any(values != np.round(values)):
        raise ValueError(f"adata.layers[{layer!r}] contains non-integer values; raw counts are required")
    if len(set(map(str, adata.var_names))) != adata.n_vars:
        raise ValueError("var_names must be unique")


def _required_column(obs, key, label) -> np.ndarray:
    if key not in obs.columns:
        raise KeyError(f"{label} {key!r} is not an obs column")
    col = obs[key]
    if col.isna().any():
        raise ValueError(f"obs[{key!r}] contains missing values")
    return np.asarray(col.astype(str), dtype=object)


def _check_one_condition_per_donor(donors, conds) -> None:
    pairs = pd.DataFrame({"d": donors, "c": conds}).drop_duplicates()
    bad = pairs.d[pairs.d.duplicated()].unique().tolist()
    if bad:
        raise ValueError(f"donors with more than one condition: {bad[:5]}")


def _excluded_mask(genes, exclude_genes) -> np.ndarray:
    if exclude_genes is None:
        return np.zeros(len(genes), dtype=bool)
    if isinstance(exclude_genes, str):
        pattern = re.compile(exclude_genes)
        return np.array([pattern.search(g) is not None for g in genes], dtype=bool)
    names = set(map(str, exclude_genes))
    return np.array([g in names for g in genes], dtype=bool)


def _config_record(config):
    if config is None:
        return None
    return config.to_dict() if isinstance(config, IDCConfig) else dict(config)


def _resolve_config(config, params) -> IDCConfig:
    """User config (IDCConfig or mapping) with the data section and the individual-argument overrides applied."""
    if config is None:
        base = IDCConfig()
        given = {}
    elif isinstance(config, IDCConfig):
        base = config
        given = _non_default(config.to_dict(), IDCConfig().to_dict())
        given = {} if given is _SAME else given
    else:
        base = IDCConfig.from_mapping(config)
        given = dict(config)
    resolved = base.to_dict()

    def override(path, value):
        node_given, node = given, resolved
        for key in path[:-1]:
            node_given = node_given.get(key, {}) if isinstance(node_given, dict) else {}
            node = node[key]
        if isinstance(node_given, dict) and path[-1] in node_given and node_given[path[-1]] != value:
            warnings.warn(f"config value {'.'.join(path)}={node_given[path[-1]]!r} is overridden by {value!r}",
                          stacklevel=3)
        node[path[-1]] = value

    data = {"expression_source": "X", "upstream_transform": "identity", "upstream_target_sum": None,
            "control_label": str(params["control"]), "case_label": str(params["case"]), "donor_key": params["donor_key"],
            "cell_type_key": None, "target_cell_type": None}
    for key, value in data.items():
        override(("data", key), value)
    if params["pu_max_iter"] is not None:
        override(("pu", "max_iter"), params["pu_max_iter"])
    if params["pu_support"] is not None:
        allowed = {f.name for f in PUSupportConfig.__dataclass_fields__.values()}
        unknown = set(params["pu_support"]) - allowed
        if unknown:
            raise ValueError(f"unknown pu_support keys: {sorted(unknown)}")
        for key, value in params["pu_support"].items():
            override(("pu", "support", key), value)
    if resolved["method"].get("gene_filter") is not None:
        warnings.warn("config method.gene_filter is not applied by idc.tl.fit; use exclude_genes", stacklevel=3)
    return IDCConfig.from_mapping(resolved)


def _non_default(value, default):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            sub = _non_default(item, default.get(key) if isinstance(default, dict) else None)
            if sub is not _SAME:
                out[key] = sub
        return out if out else _SAME
    return _SAME if value == default else value


_SAME = object()


def _to_json(value) -> str:
    """``params`` / ``config`` as stored in ``uns["idc"]``: a JSON string (h5ad cannot store None in every anndata
    version). Read back with ``idc.get.params`` / ``idc.get.config``."""
    def plain(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(f"cannot store {type(x).__name__} in uns['idc']")
    return json.dumps(value, sort_keys=True, default=plain)


# ------------------------------------------------------------------------------------------------ within-donor DE test
_DE_COLUMNS = ["celltype", "gene", "DL_log2", "DL_SE_log2", "DL_z", "DL_p", "DL_BH", "delta_log2", "n_donors_fit", "I2",
               "tested", "v2_log2FC", "v2_BH"]
_DE_DONOR_COLUMNS = ["celltype", "gene", "donor", "log2_effect", "score_range"]
_MODEL_KEYS = ("donor_key", "condition_key", "case", "control", "celltype_key", "normalize", "layer", "mode", "n_splits",
               "min_cpm")


def within_donor_test(adata, model: IDCModel, *, celltype: str, score: Literal["heldout", "full"] | None = None,
                      test_genes: Sequence[str] | None = None, n_bins: int = 6, threshold: float = 0.5,
                      min_cells_per_state: int = 20, min_total: int = 3, min_samples_nonzero: int = 2,
                      min_donors: int = 2, layer: str = "counts", copy: bool = False,
                      verbose: bool = True):
    """Within-donor DE along the IDC score for one cell type (final manuscript DL test), from ``idc.tl.fit`` output.

    Only the cells of ``celltype`` from case donors are tested; control donors and donors of other conditions are not
    passed to the low-level test. For each case donor d, the cell score and the leave-gene-out (LGO) scores come from
    the same frozen model:

    - ``score=None`` follows ``uns["idc"]["score_mode"]``. Held-out modes (``"lodo"``/``"kfold"``): cell score
      ``obs["idc_score"]`` and LGO from the fold model that held out d.
    - ``score="full"`` (or ``score_mode == "full"``): ``obs["idc_score_full"]`` and LGO from the full model. This scores
      cells with a model trained on them, so a warning is issued.

    LGO objects are built with ``LeaveGeneOutScores.from_compact_state`` from the model's own input (``layers[layer]``
    restricted to the model's genes, normalized as in ``fit``).

    ``test_genes=None`` tests the genes whose mean donor-pseudobulk CPM (raw counts, donors equally weighted) over the
    case and control donors of ``celltype`` is greater than the ``min_cpm`` used by ``fit`` (all genes if it was
    ``None``). ``exclude_genes`` is NOT applied: mitochondrial and ribosomal-protein genes stay testable, as in the
    manuscript.

    The DL conditions (``n_bins``, ``threshold``, ``min_cells_per_state``, ``min_total``, ``min_samples_nonzero``,
    ``min_donors``) are passed to :func:`idc.within_donor_dl.within_donor_test`; see its docstring.

    ``verbose=True`` logs the progress (``INFO``, logger ``"idc"``; see :func:`fit`); ``False``: no progress lines.

    Writes ``uns["idc"]["de"]`` (one row per gene), ``["de_donor"]`` (gene x donor: ``log2_effect``, ``score_range``)
    and ``["de_info"][celltype]`` (donors, delta factor, the arguments used, auxiliary model info). Rows of the same
    cell type are replaced; other cell types are kept. Returns the copy if ``copy`` else ``None``.
    """
    from .get import config as _get_config, params as _get_params
    from .within_donor_dl import within_donor_test as _dl_test
    from .within_donor_nb import LeaveGeneOutScores

    if score not in (None, "heldout", "full"):
        raise ValueError("score must be None, 'heldout' or 'full'")
    if "idc" not in adata.uns:
        raise KeyError('adata.uns["idc"] is absent; run idc.tl.fit first')
    fit_params = _get_params(adata)
    for key in _MODEL_KEYS:
        if model.params.get(key) != fit_params.get(key):
            raise ValueError(f"model and adata come from different idc.tl.fit calls ({key}: "
                             f"{model.params.get(key)!r} vs {fit_params.get(key)!r})")
    if model.config != _get_config(adata):
        raise ValueError("model and adata come from different idc.tl.fit calls (config differs)")
    celltype = str(celltype)
    if celltype not in model.celltypes:
        raise KeyError(f"cell type {celltype!r} has no fitted model; fitted: {sorted(model.celltypes)}")
    if layer not in adata.layers:
        raise KeyError(f"adata.layers[{layer!r}] with raw counts is required")
    score_mode = adata.uns["idc"]["score_mode"]
    use_full = score == "full" or score_mode == "full"
    if score == "heldout" and score_mode == "full":
        raise ValueError("score='heldout' is unavailable: idc.tl.fit ran with mode='full'")
    if use_full:
        warnings.warn("within_donor_test uses the full model: cells are scored by a model trained on them, which can "
                      "inflate the score separation; prefer held-out scores (mode='lodo' or 'kfold')", stacklevel=2)

    obs = adata.obs
    ct_key = fit_params["celltype_key"]
    in_type = np.ones(adata.n_obs, bool) if ct_key is None else np.asarray(obs[ct_key].astype(str) == celltype)
    conds = np.asarray(obs[fit_params["condition_key"]].astype(str))
    donors_all = np.asarray(obs[fit_params["donor_key"]].astype(str))
    case_rows = np.flatnonzero(in_type & (conds == str(fit_params["case"])))
    labelled_rows = np.flatnonzero(in_type & np.isin(conds, [str(fit_params["case"]), str(fit_params["control"])]))
    score_col = "idc_score_full" if use_full else "idc_score"
    cell_score = obs[score_col].to_numpy(dtype=np.float64)[case_rows]
    if len(case_rows) == 0 or not np.isfinite(cell_score).all():
        raise ValueError(f"no complete {score_col} for the case cells of {celltype!r}; was it fitted by idc.tl.fit?")

    counts_all = sp.csr_matrix(adata.layers[layer])
    var = np.asarray(adata.var_names.astype(str))
    if test_genes is None:
        keep = np.ones(len(var), bool)
        if fit_params.get("min_cpm") is not None:
            keep = _mean_donor_cpm(counts_all[labelled_rows], donors_all[labelled_rows]) > fit_params["min_cpm"]
        genes = list(var[keep])
    else:
        genes = [str(g) for g in test_genes]
        unknown = sorted(set(genes) - set(var))
        if unknown:
            raise KeyError(f"test_genes not in var_names: {unknown[:5]}")
    if not genes:
        raise ValueError("no test genes")
    gi = pd.Index(var).get_indexer(genes)
    C = sp.csr_matrix(counts_all[case_rows][:, gi]).astype(np.float64)
    donor = donors_all[case_rows]

    ct_model = model.celltypes[celltype]
    fold_of = {d: f for f, held in ct_model.fold_donors.items() for d in held}
    sub = adata[case_rows]
    lg, source = {}, {}
    with progress_logging(verbose) as log:
        log(f"{celltype}: within-donor test of {len(genes)} genes in {len(case_rows)} cells of {len(set(donor))} "
            "case donors")
        case_donors = sorted(set(donor))
        counter = StepCounter(log, celltype, "leave-gene-out scores", len(case_donors))
        for d in case_donors:
            step_start = time.perf_counter()
            if use_full:
                fold = "full"
            elif d in fold_of:
                fold = fold_of[d]
            else:
                raise ValueError(f"case donor {d!r} is in no fold of the model")
            rows = np.flatnonzero(donor == d)
            inputs = model.model_input(sub[rows], celltype, fold)
            lg[d] = LeaveGeneOutScores.from_compact_state(ct_model.state(fold), inputs.X, list(inputs.var_names), genes)
            if not np.allclose(lg[d].full, cell_score[rows], rtol=0, atol=1e-10):
                raise ValueError(f"LGO scores of donor {d!r} do not reproduce obs[{score_col!r}]; "
                                 "is this the model returned by the idc.tl.fit call that wrote adata?")
            source[d] = fold
            counter.finished(f"donor {d}", step_start)

        step_start = time.perf_counter()
        try:  # genes without enough fitted donors give NaN through 0/0 in the low-level pooling; not an error
            with np.errstate(divide="ignore", invalid="ignore"):
                table, slopes, ranges, info = _dl_test(C, donor, cell_score, genes, lg, n_bins=n_bins, threshold=threshold,
                                                       min_cells_per_state=min_cells_per_state, min_total=min_total,
                                                       min_samples_nonzero=min_samples_nonzero, min_donors=min_donors)
        except Exception as exc:  # re-raised with context, same type
            try:
                wrapped = type(exc)(f"within-donor test for cell type {celltype!r} failed ({len(set(donor))} case donors, "
                                    f"threshold={threshold}, min_cells_per_state={min_cells_per_state}): {exc}")
            except Exception:
                raise exc
            raise wrapped from exc
        log(f"{celltype}: DL test done in {duration(time.perf_counter() - step_start)}")

    target = adata.copy() if copy else adata
    store = target.uns["idc"]
    de = table.reset_index(names="gene")
    de.insert(0, "celltype", celltype)
    de = de[_DE_COLUMNS].astype({"n_donors_fit": np.int64, "tested": bool})
    long = pd.DataFrame({"celltype": celltype, "gene": np.repeat(slopes.index.astype(str), slopes.shape[1]),
                         "donor": np.tile(slopes.columns.astype(str), slopes.shape[0]),
                         "log2_effect": slopes.to_numpy().ravel(), "score_range": ranges.to_numpy().ravel()})
    store["de"] = _replace_rows(store.get("de"), de, celltype, _DE_COLUMNS)
    store["de_donor"] = _replace_rows(store.get("de_donor"), long, celltype, _DE_DONOR_COLUMNS)
    de_info = dict(store.get("de_info", {}))
    de_info[celltype] = {
        "donors": [str(d) for d in info["donors"]], "n_donors": int(info["n_donors"]),
        "delta_factor": float(info["delta_factor"]), "score": "full" if use_full else "heldout",
        "score_mode": str(score_mode), "lgo_model": [str(source[d]) for d in sorted(source)],
        "n_bins": int(n_bins), "threshold": float(threshold), "min_cells_per_state": int(min_cells_per_state),
        "min_total": int(min_total), "min_samples_nonzero": int(min_samples_nonzero), "min_donors": int(min_donors),
        "n_test_genes": len(genes), "test_genes": "default" if test_genes is None else "user", "layer": layer,
        "v2_info": _jsonable_info(info["v2_info"]),
    }
    store["de_info"] = de_info
    return target if copy else None


def _replace_rows(old, new: pd.DataFrame, celltype: str, columns) -> pd.DataFrame:
    if old is None or len(old) == 0:
        return new.reset_index(drop=True)
    kept = old[old.celltype.astype(str) != celltype]
    return pd.concat([kept, new], ignore_index=True)[columns]


def _jsonable_info(info: dict) -> dict:
    """Keep the h5ad-storable entries of the auxiliary-model info (numbers, strings and lists of them)."""
    out = {}
    for key, value in info.items():
        if isinstance(value, (bool, np.bool_)):
            out[key] = bool(value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            out[key] = value.item() if isinstance(value, np.generic) else value
        elif isinstance(value, (str, np.str_)):
            out[key] = str(value)
        elif isinstance(value, (list, tuple, np.ndarray)) and all(isinstance(v, (int, float, str, np.generic)) for v in value):
            out[key] = [v.item() if isinstance(v, np.generic) else v for v in value]
    return out
