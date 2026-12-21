"""Read IDC results written by ``idc.tl.fit`` (``idc.get``). Nothing here writes to ``adata``."""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np
import pandas as pd

from .model import IDCModel, pu_diagnostics_table

__all__ = ["celltype_summary", "config", "de_results", "donor_burden", "gene_contributions", "params",
           "pu_diagnostics", "subset"]


def _idc(adata) -> dict:
    if "idc" not in adata.uns:
        raise KeyError('adata.uns["idc"] is absent; run idc.tl.fit first')
    return adata.uns["idc"]


def _celltypes(adata) -> list[str]:
    return [str(c) for c in _idc(adata)["celltype_summary"]["celltype"]]


def _check_celltype(adata, celltype) -> str:
    names = _celltypes(adata)
    if str(celltype) not in names:
        raise KeyError(f"cell type {celltype!r} was not fitted; fitted: {names}")
    return str(celltype)


def params(adata) -> dict[str, Any]:
    """Arguments of the ``idc.tl.fit`` call (stored as JSON in ``uns["idc"]["params"]``)."""
    return json.loads(_idc(adata)["params"])


def config(adata) -> dict[str, Any]:
    """The resolved ``IDCConfig`` used by ``idc.tl.fit``, as a dict (``IDCConfig.from_mapping`` accepts it)."""
    return json.loads(_idc(adata)["config"])


def de_results(adata, celltype: str | None = None, tested_only: bool = True) -> pd.DataFrame:
    """Within-donor DE table written by ``idc.tl.within_donor_test`` (one row per cell type and gene).

    ``tested_only=True`` keeps the genes with ``tested`` true (enough fitted donors); use ``DL_p`` / ``DL_BH``, not the
    auxiliary ``v2_*`` columns.

    ``in_projection`` (added here): whether the gene is used by the cell type's full model, i.e. is listed by
    :func:`gene_contributions`. It is false for genes left out of the fit by ``exclude_genes`` and for genes with zero
    standard deviation in the control cells, which are still tested. ``<NA>``: the gene is no longer in ``adata``.
    """
    if "de" not in _idc(adata):
        raise KeyError('adata.uns["idc"]["de"] is absent; run idc.tl.within_donor_test first')
    table = _idc(adata)["de"].copy()
    if celltype is not None:
        table = table[table.celltype.astype(str) == str(celltype)]
    if tested_only:
        table = table[table.tested.astype(bool)]
    table = table.reset_index(drop=True)
    table["in_projection"] = _in_projection(adata, table)
    return table


def _in_projection(adata, table: pd.DataFrame) -> pd.Series:
    contribution = adata.varm["idc_contribution"]
    out = pd.Series(pd.NA, index=table.index, dtype="boolean")
    position = pd.Index(adata.var_names.astype(str)).get_indexer(table.gene.astype(str))
    for name in table.celltype.astype(str).unique():
        rows = (table.celltype.astype(str) == name).to_numpy() & (position >= 0)
        out[rows] = np.isfinite(contribution[name].to_numpy())[position[rows]]
    return out


def celltype_summary(adata) -> pd.DataFrame:
    """One row per cell type: status/reason, donor and cell counts, AUROC and Mann-Whitney test of held-out burden."""
    # "pu_status" is present only in results written by earlier versions; see pu_diagnostics
    return _idc(adata)["celltype_summary"].drop(columns="pu_status", errors="ignore").copy()


def pu_diagnostics(adata, celltype: str | None = None) -> pd.DataFrame:
    """Numbers about the PU iterations of every fit: one row per cell type and fold (``fold="full"``: full model).

    ``adata``: the AnnData written by ``idc.tl.fit``, or an ``IDCModel`` (from ``idc.tl.fit(..., return_model=True)`` or
    ``idc.load``). Each PU iteration refits the classifier and relabels the case cells as positive or negative; it stops
    when no label changes or after ``max_iterations``. The table only reports; no threshold is applied.

    Columns: ``n_iterations``, ``max_iterations``; ``n_case_cells`` (case cells in PU training, the only cells whose label
    can change); ``n_changed_first`` and ``n_changed_last`` (labels changed in the first and last iteration);
    ``fraction_changed_last`` (of ``n_case_cells``); ``n_added_last`` and ``n_removed_last`` (cells that became positive
    and negative); ``jaccard_last`` (overlap of the positive sets before and after the last iteration);
    ``n_positive_initial``, ``n_positive`` and ``fraction_positive`` (positive case cells at the start, at the end, and
    the latter as a fraction of ``n_case_cells``). ``heldout_donors``: donors left out of the fit, comma-separated.
    """
    if isinstance(adata, IDCModel):
        names, table = list(adata.celltypes), pu_diagnostics_table(adata.celltypes)
        missing = bool(names) and table.empty
    else:
        names, table = _celltypes(adata), _idc(adata).get("pu_diagnostics")
        missing = table is None
    if missing:
        raise KeyError("no PU diagnostics: these results were written by an earlier version of idc; rerun idc.tl.fit")
    if celltype is not None:
        if str(celltype) not in names:
            raise KeyError(f"cell type {celltype!r} was not fitted; fitted: {names}")
        table = table[table.celltype.astype(str) == str(celltype)]
    return table.reset_index(drop=True).copy()


def donor_burden(adata, celltype: str | None = None, score: Literal["heldout", "full"] | None = None) -> pd.DataFrame:
    """Mean cell score per donor (``celltype, donor, condition, role, n_cells, burden, burden_full``).

    ``score=None`` or ``"heldout"``: ``burden`` follows ``uns["idc"]["score_mode"]`` (held-out scores, or full-model
    scores when the mode is ``"full"``). ``score="full"``: ``burden`` is replaced by the full-model burden.
    """
    if score not in (None, "heldout", "full"):
        raise ValueError("score must be None, 'heldout' or 'full'")
    table = _idc(adata)["donor_burden"].copy()
    if celltype is not None:
        table = table[table.celltype.astype(str) == _check_celltype(adata, celltype)]
    if score == "full":
        table["burden"] = table["burden_full"]
    return table.reset_index(drop=True)


def gene_contributions(adata, celltype: str, n_top: int | None = None) -> pd.DataFrame:
    """Genes used by ``celltype``'s full model: ``gene, contribution, loading_1, loading_2, ..., rank`` (descending)."""
    celltype = _check_celltype(adata, celltype)
    contribution = adata.varm["idc_contribution"]
    if celltype not in contribution.columns:
        raise KeyError(f"no gene contributions for {celltype!r}")
    table = pd.DataFrame({"gene": adata.var_names.astype(str), "contribution": contribution[celltype].to_numpy()})
    j = 1
    while f"idc_loading_{j}" in adata.varm:
        table[f"loading_{j}"] = adata.varm[f"idc_loading_{j}"][celltype].to_numpy()
        j += 1
    table = table[np.isfinite(table.contribution)].sort_values("contribution", ascending=False, kind="stable")
    table["rank"] = np.arange(1, len(table) + 1)
    table = table.reset_index(drop=True)
    return table if n_top is None else table.head(int(n_top))


def subset(adata, celltype: str, *, include_heldout_condition: bool = True):
    """View of ``adata`` with the cells of ``celltype`` that have IDC coordinates (``X_idc`` not NaN)."""
    celltype = _check_celltype(adata, celltype)
    key = params(adata).get("celltype_key")
    mask = np.isfinite(np.asarray(adata.obsm["X_idc"])).all(axis=1)
    if key is not None:
        mask &= np.asarray(adata.obs[key].astype(str) == celltype)
    if not include_heldout_condition:
        mask &= np.asarray(adata.obs["idc_role"] != "heldout_condition")
    return adata[mask]
