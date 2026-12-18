"""Plots of IDC results (``idc.pl``). Matplotlib only; every function returns a ``matplotlib.figure.Figure``.

Figures are created with ``matplotlib.figure.Figure`` (not ``pyplot``), so no global figure state is kept; in Jupyter the
returned figure is displayed as the cell result. Pass ``save="path.png"`` to write it. Nothing here writes to ``adata``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import get

__all__ = ["celltype_summary", "embedding", "volcano", "gene_contributions"]

_CONDITION_COLORS = {"control": "#4C72B0", "case": "#C44E52", "other": "#8C8C8C"}


def _figure(width: float, height: float):
    from matplotlib.figure import Figure

    return Figure(figsize=(width, height), layout="constrained")


def _finish(fig, save):
    if save is not None:
        fig.savefig(Path(save), dpi=150)
    return fig


def _grid(fig, n_panels: int, ncols: int):
    ncols = max(1, min(ncols, n_panels))
    nrows = int(np.ceil(n_panels / ncols))
    axes = np.atleast_1d(fig.subplots(nrows, ncols, squeeze=False).ravel())
    for ax in axes[n_panels:]:
        ax.remove()
    return list(axes[:n_panels])


# ------------------------------------------------------------------------------------------------- celltype_summary
def celltype_summary(adata, celltypes: Sequence[str] | None = None, score: Literal["heldout", "full"] | None = None, *,
                     kind: Literal["auto", "box", "auroc"] = "auto", max_box_celltypes: int = 6, ncols: int = 3,
                     save: str | Path | None = None):
    """Donor burden by condition per cell type, or an AUROC overview when there are many cell types.

    ``kind="box"``: one panel per fitted cell type with box plots and donor points per condition (control, other
    conditions not used for training, case); the title gives AUROC and the one-sided Mann-Whitney P (case > control) of
    the plotted burden. ``kind="auroc"``: one row per cell type, AUROC as a dot coloured by -log10 P. ``"auto"`` uses
    ``"box"`` for at most ``max_box_celltypes`` fitted cell types, else ``"auroc"``. Skipped cell types are listed in
    a note (box) or as grey rows (auroc).

    ``score=None`` follows ``uns["idc"]["score_mode"]``; ``score="full"`` uses the full-model burden. Full-model scores
    come from models trained on the same donors, so separation is optimistic; a warning is issued.
    """
    from .tl import _burden_test

    params = get.params(adata)
    case, control = str(params["case"]), str(params["control"])
    summary = get.celltype_summary(adata)
    if celltypes is not None:
        wanted = [str(c) for c in celltypes]
        unknown = sorted(set(wanted) - set(summary.celltype.astype(str)))
        if unknown:
            raise KeyError(f"cell types not in celltype_summary: {unknown}")
        summary = summary[summary.celltype.astype(str).isin(wanted)]
    full = score == "full" or adata.uns["idc"]["score_mode"] == "full"
    if full:
        warnings.warn("plotting full-model scores: these models were trained on the same donors, so case/control "
                      "separation is optimistic; use held-out scores (mode='lodo' or 'kfold') for evaluation",
                      stacklevel=2)
    burden = get.donor_burden(adata, score="full" if score == "full" else None)
    fitted = summary[summary.status == "ok"].celltype.astype(str).tolist()
    skipped = summary[summary.status != "ok"]
    if kind not in ("auto", "box", "auroc"):
        raise ValueError("kind must be 'auto', 'box' or 'auroc'")
    if kind == "auto":
        kind = "box" if len(fitted) <= max_box_celltypes else "auroc"
    stats = {ct: _burden_test(burden[burden.celltype.astype(str) == ct], case, control) for ct in fitted}
    label = "full-model burden" if full else "held-out burden"

    if kind == "auroc":
        rows = fitted + skipped.celltype.astype(str).tolist()
        fig = _figure(6.0, max(2.4, 1.2 + 0.32 * len(rows)))
        ax = fig.subplots()
        y = np.arange(len(rows))[::-1]
        auroc = np.array([stats[c][0] for c in fitted], float)
        logp = -np.log10(np.maximum(np.array([stats[c][2] for c in fitted], float), np.finfo(float).tiny))
        if fitted:
            points = ax.scatter(auroc, y[:len(fitted)], c=logp, cmap="viridis", s=45, zorder=3)
            fig.colorbar(points, ax=ax, label="-log10 P")
        ax.axvline(0.5, color="#BBBBBB", lw=1, zorder=1)
        ax.set_yticks(y, fitted + [f"{c} (skipped)" for c in rows[len(fitted):]])
        for tick in ax.get_yticklabels()[len(fitted):]:
            tick.set_color("#8C8C8C")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel(f"AUROC ({label})")
        ax.set_title("IDC cell-type summary (P: Mann-Whitney, case > control)", fontsize=10)
        return _finish(fig, save)

    n = max(len(fitted), 1)
    fig = _figure(3.2 * min(ncols, n), 3.0 * int(np.ceil(n / ncols)) + (0.4 if len(skipped) else 0))
    if not fitted:
        ax = fig.subplots()
        ax.axis("off")
        ax.text(0.5, 0.5, "no fitted cell types", ha="center", va="center")
    for ax, ct in zip(_grid(fig, len(fitted), ncols) if fitted else [], fitted):
        table = burden[burden.celltype.astype(str) == ct]
        others = sorted(set(table.condition.astype(str)) - {case, control})
        groups = [control] + others + [case]
        values = [table.loc[table.condition.astype(str) == g, "burden"].to_numpy(float) for g in groups]
        colors = [_CONDITION_COLORS["control"]] + [_CONDITION_COLORS["other"]] * len(others) + [_CONDITION_COLORS["case"]]
        positions = np.arange(len(groups))
        nonempty = [i for i, v in enumerate(values) if len(v)]
        ax.boxplot([values[i] for i in nonempty], positions=positions[nonempty], widths=0.55, showfliers=False,
                   medianprops={"color": "black"})
        rng = np.random.default_rng(0)
        for i, (v, color) in enumerate(zip(values, colors)):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, color=color, s=22, zorder=3, edgecolor="white", lw=0.5)
        ax.set_xticks(positions, groups)
        ax.set_ylabel(f"Donor burden ({'full' if full else 'held-out'})")
        auroc, _, p, _ = stats[ct]
        ax.set_title(f"{ct}\nAUROC = {auroc:.2f}, P = {p:.2g}", fontsize=10)
    if len(skipped):
        note = "; ".join(f"{c}: skipped" for c in skipped.celltype.astype(str))
        fig.text(0.01, 0.0, note, ha="left", va="bottom", fontsize=8, color="#8C8C8C")
    return _finish(fig, save)


# --------------------------------------------------------------------------------------------------------- embedding
def embedding(adata, celltype: str, color: str | Sequence[str] = "idc_score", *, rotate: bool = True, hist: bool = False,
              layer: str = "counts", max_cells: int | None = None, random_state: int = 0, ncols: int = 3,
              point_size: float | None = None, save: str | Path | None = None):
    """Cells of one cell type on its IDC coordinates (``obsm["X_idc"]``, full-model cell scores).

    Each cell type has its own model, so axes of different cell types mean different things: a cell type is required
    and cells of several cell types are never drawn together.

    ``color``: an ``obs`` column or a gene name (coloured by log1p(1e4 * count / cell total) from ``layers[layer]``), or
    a list of them (one panel each). Numeric non-boolean columns and genes are continuous; others are categorical.
    ``rotate=True`` centres the displayed cells and rotates them onto their principal axes (SVD; display only; each
    axis's sign is fixed so that its largest loading is positive). ``hist=True`` adds a histogram of ``idc_score`` by
    condition. ``max_cells`` draws at most that many cells, chosen with ``random_state``.
    """
    if celltype is None:
        raise ValueError("celltype is required: IDC axes differ between cell types")
    summary = get.celltype_summary(adata).set_index("celltype")
    if str(celltype) in summary.index and summary.loc[str(celltype), "status"] != "ok":
        raise KeyError(f"cell type {celltype!r} was not fitted (skipped: {summary.loc[str(celltype), 'reason']})")
    cells = get.subset(adata, celltype)
    if max_cells is not None and cells.n_obs > max_cells:
        keep = np.sort(np.random.default_rng(random_state).choice(cells.n_obs, int(max_cells), replace=False))
        cells = cells[keep]
    coords = np.asarray(cells.obsm["X_idc"], dtype=float)[:, :2]
    if rotate:
        centred = coords - coords.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        vt *= np.sign(vt[np.arange(len(vt)), np.argmax(np.abs(vt), axis=1)])[:, None]
        coords = centred @ vt.T
    colors = [color] if isinstance(color, str) else list(color)
    if not colors:
        raise ValueError("color must name at least one obs column or gene")
    params = get.params(adata)
    n_panels = len(colors) + int(hist)
    fig = _figure(4.0 * min(ncols, n_panels), 3.6 * int(np.ceil(n_panels / ncols)))
    axes = _grid(fig, n_panels, ncols)
    size = point_size if point_size is not None else max(2.0, min(20.0, 4000.0 / max(cells.n_obs, 1)))
    for ax, key in zip(axes, colors):
        values, categorical = _color_values(cells, key, layer)
        if categorical:
            cats = pd.Categorical(values)
            palette = (_palette(len(cats.categories)) if key != params["condition_key"]
                       else [_condition_color(str(c), params) for c in cats.categories])
            for i, cat in enumerate(cats.categories):
                m = np.asarray(cats == cat)
                ax.scatter(coords[m, 0], coords[m, 1], s=size, color=palette[i], label=str(cat), lw=0)
            ax.legend(fontsize=7, markerscale=1.5, frameon=False, loc="best")
        else:
            order = np.argsort(np.nan_to_num(values, nan=-np.inf), kind="stable")
            points = ax.scatter(coords[order, 0], coords[order, 1], c=values[order], s=size, cmap="viridis", lw=0)
            fig.colorbar(points, ax=ax, shrink=0.8)
        ax.set_xlabel("IDC 1")
        ax.set_ylabel("IDC 2")
        ax.set_title(str(key), fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    if hist:
        ax = axes[-1]
        condition = cells.obs[params["condition_key"]].astype(str)
        bins = np.linspace(0, 1, 26)
        for cond in sorted(set(condition), key=lambda c: (c == str(params["case"]), c != str(params["control"]), c)):
            ax.hist(cells.obs.loc[condition == cond, "idc_score"].to_numpy(float), bins=bins, histtype="step", lw=1.5,
                    density=True, label=cond, color=_condition_color(cond, params))
        ax.set_xlabel("idc_score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7, frameon=False)
        ax.set_title("Cell score by condition", fontsize=10)
    fig.suptitle(f"{celltype} (axes specific to this cell type)", fontsize=11)
    return _finish(fig, save)


def _color_values(cells, key: str, layer: str):
    if key in cells.obs.columns:
        column = cells.obs[key]
        numeric = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
        if numeric and not isinstance(column.dtype, pd.CategoricalDtype):
            return column.to_numpy(dtype=float, na_value=np.nan), False
        return column.astype(str).to_numpy(), True
    names = pd.Index(cells.var_names.astype(str))
    if key in names:
        if layer not in cells.layers:
            raise KeyError(f"layers[{layer!r}] is needed to colour by gene {key!r}")
        counts = sp.csr_matrix(cells.layers[layer], dtype=np.float64)
        totals = np.asarray(counts.sum(axis=1)).ravel()
        column = np.asarray(counts[:, names.get_loc(key)].todense()).ravel()
        return np.log1p(1e4 * np.divide(column, totals, out=np.zeros_like(column), where=totals > 0)), False
    raise KeyError(f"color {key!r} is neither an obs column nor a gene name")


def _palette(n: int):
    from matplotlib import colormaps

    cmap = colormaps["tab10" if n <= 10 else "tab20"]
    return [cmap(i % cmap.N) for i in range(n)]


def _condition_color(cond: str, params) -> str:
    if cond == str(params["case"]):
        return _CONDITION_COLORS["case"]
    if cond == str(params["control"]):
        return _CONDITION_COLORS["control"]
    return _CONDITION_COLORS["other"]


# ----------------------------------------------------------------------------------------------------------- volcano
def volcano(adata, celltype: str, n_label: int = 10, alpha: float = 0.05, *, save: str | Path | None = None):
    """Volcano plot of the within-donor test: ``delta_log2`` against -log10(``DL_BH``), tested genes only.

    Genes with ``DL_BH < alpha`` are coloured by direction; the ``n_label`` significant genes with the smallest
    ``DL_BH`` (ties: largest ``|delta_log2|``) are named. ``DL_BH`` of 0 is drawn at the smallest positive float.
    """
    table = get.de_results(adata, celltype, tested_only=True)
    fig = _figure(5.0, 4.2)
    ax = fig.subplots()
    x = table.delta_log2.to_numpy(float)
    y = -np.log10(np.maximum(table.DL_BH.to_numpy(float), np.finfo(float).tiny))
    significant = table.DL_BH.to_numpy(float) < alpha
    up, down = significant & (x > 0), significant & (x < 0)
    ax.scatter(x[~significant], y[~significant], s=10, color="#BBBBBB", lw=0, label="not significant")
    ax.scatter(x[up], y[up], s=14, color=_CONDITION_COLORS["case"], lw=0, label=f"up (BH < {alpha:g})")
    ax.scatter(x[down], y[down], s=14, color=_CONDITION_COLORS["control"], lw=0, label=f"down (BH < {alpha:g})")
    ranked = table[significant].assign(_abs=np.abs(x[significant])).sort_values(["DL_BH", "_abs"],
                                                                                 ascending=[True, False])
    for _, row in ranked.head(int(n_label)).iterrows():
        ax.annotate(str(row.gene), (row.delta_log2, -np.log10(max(row.DL_BH, np.finfo(float).tiny))), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(-np.log10(alpha), color="#999999", lw=0.8, ls="--")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("delta_log2")
    ax.set_ylabel("-log10(DL_BH)")
    ax.set_title(f"{celltype}: within-donor test ({len(table)} tested genes)", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    return _finish(fig, save)


# ------------------------------------------------------------------------------------------------ gene_contributions
def gene_contributions(adata, celltype: str, n_top: int = 20, *, save: str | Path | None = None):
    """Horizontal bars of the ``n_top`` largest gene contribution scores of one cell type (largest on top)."""
    table = get.gene_contributions(adata, celltype, n_top=n_top)
    fig = _figure(4.5, 0.8 + 0.25 * max(len(table), 1))
    ax = fig.subplots()
    ax.barh(np.arange(len(table))[::-1], table.contribution.to_numpy(float), color="#4C72B0")
    ax.set_yticks(np.arange(len(table))[::-1], table.gene.astype(str))
    ax.set_xlabel("Gene contribution score")
    ax.set_title(f"{celltype}: top {len(table)} genes", fontsize=10)
    return _finish(fig, save)
