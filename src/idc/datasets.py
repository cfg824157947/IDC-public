"""Synthetic case-control single-cell data for tutorials and tests (no downloads, no external parameters)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse

__all__ = ["make_toy"]


def make_toy(*, n_donors_case: int = 8, n_donors_control: int = 8, n_cells_per_donor: int = 300, n_genes: int = 1000,
             cell_types: Sequence[str] = ("Beta", "Alpha"), affected_cell_type: str | None = "Beta",
             de_fraction: float = 0.05, de_log2fc: float = 1.5, affected_fraction: tuple[float, float] = (0.1, 0.9),
             mean_shape: float = 0.6, mean_scale: float = 1.5, celltype_log_sd: float = 0.5, donor_log_sd: float = 0.2,
             library_log_sd: float = 0.3, nb_size: float = 5.0, case: str = "case", control: str = "control",
             seed: int = 0):
    """Simulate raw counts of a small case-control study with donors, cell types and a disease-associated cell state.

    The data are drawn from random numbers only; they do not use any external data set or published simulation
    parameters. Results on these data are software checks, not estimates of performance on real data.

    Generative model (for each cell type ``t``, donor ``d`` and gene ``g``):

    - gene means ``m_g ~ Gamma(mean_shape, mean_scale)``, shared by all cell types, times a cell-type factor
      ``exp(N(0, celltype_log_sd))`` per cell type and gene;
    - a donor (batch) factor ``exp(N(0, donor_log_sd))`` per donor and gene, applied to all cells of the donor;
    - a library-size factor ``exp(N(0, library_log_sd))`` per cell;
    - in ``affected_cell_type`` of each case donor, a fraction ``U(*affected_fraction)`` of the cells is affected; in
      affected cells the means of the DE genes (``de_fraction`` of all genes, half up and half down) are multiplied
      by ``2**(+-de_log2fc)``. Control donors and the other cell types have no affected cells;
    - counts ``~ NegativeBinomial(mean, size=nb_size)`` (variance ``mean + mean**2 / nb_size``).

    Parameters
    ----------
    n_donors_case, n_donors_control
        Number of case and control donors.
    n_cells_per_donor
        Number of cells per donor and cell type.
    n_genes
        Number of genes, named ``Gene0001``, ``Gene0002``, ... .
    cell_types
        Cell-type names. ``affected_cell_type`` (one of them, or ``None`` for no disease effect) carries the effect;
        the others are negative controls.
    de_fraction, de_log2fc
        Fraction of genes that are differentially expressed in affected cells, and the absolute log2 fold change.
    affected_fraction
        Range of the uniform distribution of the per-case-donor fraction of affected cells.
    mean_shape, mean_scale, celltype_log_sd, donor_log_sd, library_log_sd, nb_size
        Parameters of the generative model above.
    case, control
        Condition labels.
    seed
        Seed of ``numpy.random.default_rng``; the same arguments and seed give identical data.

    Returns
    -------
    anndata.AnnData
        ``X`` and ``layers["counts"]``: integer counts (CSR, int32), cells x genes. ``obs``: ``donor``, ``condition``
        (``case`` / ``control``), ``cell_type`` and the truth ``affected`` (bool). ``var``: the truth ``de`` (bool)
        and ``de_direction`` (+1 up, -1 down, 0 not DE in affected cells). ``uns["toy"]``: the arguments and the
        per-donor affected fraction.
    """
    import anndata as ad

    cell_types = list(cell_types)
    if len(cell_types) < 1 or len(set(cell_types)) != len(cell_types):
        raise ValueError("cell_types must be non-empty and unique")
    if affected_cell_type is not None and affected_cell_type not in cell_types:
        raise ValueError("affected_cell_type must be one of cell_types or None")
    for name, v in (("n_donors_case", n_donors_case), ("n_donors_control", n_donors_control),
                    ("n_cells_per_donor", n_cells_per_donor), ("n_genes", n_genes)):
        if not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{name} must be a positive integer")
    lo, hi = affected_fraction
    if not 0 <= lo <= hi <= 1:
        raise ValueError("affected_fraction must satisfy 0 <= low <= high <= 1")
    if not 0 <= de_fraction <= 1:
        raise ValueError("de_fraction must be in [0, 1]")

    rng = np.random.default_rng(seed)
    n_de = int(round(de_fraction * n_genes))
    de_idx = rng.choice(n_genes, size=n_de, replace=False)
    direction = np.zeros(n_genes, dtype=np.int8)
    direction[de_idx[: n_de // 2]] = 1
    direction[de_idx[n_de // 2:]] = -1
    log_effect = direction * de_log2fc * np.log(2.0)

    base = rng.gamma(mean_shape, mean_scale, size=n_genes)
    ct_factor = {t: np.exp(rng.normal(0.0, celltype_log_sd, size=n_genes)) for t in cell_types}
    width = len(str(max(n_donors_case, n_donors_control)))
    donors = ([(f"control{i + 1:0{width}d}", control) for i in range(n_donors_control)]
              + [(f"case{i + 1:0{width}d}", case) for i in range(n_donors_case)])
    donor_factor = {d: np.exp(rng.normal(0.0, donor_log_sd, size=n_genes)) for d, _ in donors}
    frac = {d: (float(rng.uniform(lo, hi)) if c == case and affected_cell_type is not None else 0.0) for d, c in donors}

    blocks, obs = [], []
    for d, c in donors:
        for t in cell_types:
            n = n_cells_per_donor
            mu = (base * ct_factor[t] * donor_factor[d])[None, :] * np.exp(rng.normal(0.0, library_log_sd, size=(n, 1)))
            affected = np.zeros(n, dtype=bool)
            if t == affected_cell_type and frac[d] > 0:
                affected = rng.random(n) < frac[d]
                mu[affected] *= np.exp(log_effect)[None, :]
            counts = rng.negative_binomial(nb_size, nb_size / (nb_size + mu))
            blocks.append(sparse.csr_matrix(counts.astype(np.int32)))
            obs.append(pd.DataFrame({"donor": d, "condition": c, "cell_type": t, "affected": affected}))
    X = sparse.vstack(blocks, format="csr", dtype=np.int32)
    obs = pd.concat(obs, ignore_index=True)
    obs.index = [f"cell{i + 1:0{len(str(len(obs)))}d}" for i in range(len(obs))]
    for col, cats in (("donor", [d for d, _ in donors]), ("condition", [control, case]), ("cell_type", cell_types)):
        obs[col] = pd.Categorical(obs[col], categories=cats)
    gene_width = max(4, len(str(n_genes)))
    var = pd.DataFrame({"de": direction != 0, "de_direction": direction},
                       index=[f"Gene{i + 1:0{gene_width}d}" for i in range(n_genes)])
    adata = ad.AnnData(X, obs=obs, var=var)
    adata.layers["counts"] = X.copy()
    adata.uns["toy"] = {"params": dict(n_donors_case=n_donors_case, n_donors_control=n_donors_control,
                                       n_cells_per_donor=n_cells_per_donor, n_genes=n_genes, cell_types=cell_types,
                                       affected_cell_type=affected_cell_type, de_fraction=de_fraction,
                                       de_log2fc=de_log2fc, affected_fraction=[lo, hi], mean_shape=mean_shape,
                                       mean_scale=mean_scale, celltype_log_sd=celltype_log_sd,
                                       donor_log_sd=donor_log_sd, library_log_sd=library_log_sd, nb_size=nb_size,
                                       case=case, control=control, seed=seed),
                        "affected_fraction_per_donor": {d: frac[d] for d, _ in donors}}
    return adata
