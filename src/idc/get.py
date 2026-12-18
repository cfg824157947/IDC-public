"""Read IDC results written by ``idc.tl.fit`` (``idc.get``). Nothing here writes to ``adata``."""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np
import pandas as pd

__all__ = ["celltype_summary", "config", "de_results", "donor_burden", "gene_contributions", "params", "subset"]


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
    """
    if "de" not in _idc(adata):
        raise KeyError('adata.uns["idc"]["de"] is absent; run idc.tl.within_donor_test first')
    table = _idc(adata)["de"].copy()
    if celltype is not None:
        table = table[table.celltype.astype(str) == str(celltype)]
    if tested_only:
        table = table[table.tested.astype(bool)]
    return table.reset_index(drop=True)


def celltype_summary(adata) -> pd.DataFrame:
    """One row per cell type: status/reason, donor and cell counts, AUROC and Mann-Whitney test of held-out burden."""
    return _idc(adata)["celltype_summary"].copy()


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
