"""Fitted high-level IDC model (``IDCModel``) and its directory serialization (``idc.save`` / ``idc.load``).

An ``IDCModel`` holds, per cell type, the frozen compact prediction state of the full model and of every
cross-validation fold (see :mod:`idc.compact_state`), the genes each state was fitted on, and the settings needed to
rebuild the same input (layer, normalization). It is not stored in the AnnData object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import scipy.sparse as sp

from .compact_state import CompactPredictionState, load_compact_state, predict_compact_state, save_compact_state
from .config import IDCConfig

MODEL_SCHEMA = "idc_highlevel_model_v1"
NORMALIZE_CHOICES = ("none", "log1p_cp10k")
EXECUTION_MODE = "sparse_safe_condition_weighted"


def _package_version() -> str:
    """``importlib.metadata.version("idc-singlecell")``, or ``"unknown"`` when the distribution is not installed."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("idc-singlecell")
    except PackageNotFoundError:
        return "unknown"


def software_versions() -> dict[str, str]:
    """Versions recorded in ``uns["idc"]["version"]`` and in saved models."""
    import anndata
    import scipy
    import sklearn
    from importlib.metadata import version as _v

    def anndata_version():
        try:
            return _v("anndata")
        except Exception:  # pragma: no cover
            return str(getattr(anndata, "__version__", "unknown"))

    return {"idc": _package_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "anndata": anndata_version()}


def normalize_counts(counts: Any, normalize: str) -> sp.csr_matrix:
    """Cells x genes raw counts -> the values given to the low-level functions (CSR, float64).

    ``"none"``: the counts themselves. ``"log1p_cp10k"``: log1p(1e4 * count / cell total), the cell total taken over
    all genes of ``counts``.
    """
    if normalize not in NORMALIZE_CHOICES:
        raise ValueError(f"normalize must be one of {NORMALIZE_CHOICES}")
    X = sp.csr_matrix(counts, dtype=np.float64, copy=True)
    if normalize == "log1p_cp10k":
        totals = np.asarray(X.sum(axis=1)).ravel()
        if np.any(totals <= 0):
            raise ValueError("log1p_cp10k needs every cell to have a positive total count")
        X = sp.csr_matrix(sp.diags(1e4 / totals) @ X)
        X.data = np.log1p(X.data)
    return X


@dataclass
class CelltypeModel:
    """Frozen states for one cell type: ``full`` and ``folds[k]`` (held-out donors in ``fold_donors[k]``)."""

    celltype: str
    full: CompactPredictionState
    folds: dict[int, CompactPredictionState] = field(default_factory=dict)
    fold_donors: dict[int, tuple[str, ...]] = field(default_factory=dict)

    def state(self, fold: int | str = "full") -> CompactPredictionState:
        return self.full if fold == "full" else self.folds[int(fold)]

    def genes(self, fold: int | str = "full") -> tuple[str, ...]:
        """Genes the state was fitted on (after the CPM threshold and ``exclude_genes``), in input order."""
        return tuple(self.state(fold).projection_fit.input_gene_names)


PU_DIAGNOSTIC_COLUMNS = [
    "celltype", "fold", "heldout_donors", "n_iterations", "max_iterations", "n_case_cells", "n_changed_first",
    "n_changed_last", "fraction_changed_last", "n_added_last", "n_removed_last", "jaccard_last", "n_positive_initial",
    "n_positive", "fraction_positive"]


def pu_diagnostics_table(celltypes: dict[str, CelltypeModel]):
    """One row per cell type and fit (full model, then folds) that holds PU diagnostics; see ``idc.get.pu_diagnostics``."""
    import pandas as pd

    rows = [{"celltype": name, "fold": str(fold), "heldout_donors": ",".join(ct.fold_donors.get(fold, ())),
             **ct.state(fold).pu_diagnostics}
            for name, ct in celltypes.items() for fold in ["full", *sorted(ct.folds)]
            if ct.state(fold).pu_diagnostics is not None]
    return pd.DataFrame(rows, columns=PU_DIAGNOSTIC_COLUMNS)


@dataclass
class IDCModel:
    """Fitted models returned by ``idc.tl.fit(..., return_model=True)``.

    ``params``, ``config`` and ``version`` are the same records as ``uns["idc"]``. ``celltypes`` maps each fitted
    cell type (skipped ones are absent) to its :class:`CelltypeModel`.
    """

    params: dict[str, Any]
    config: dict[str, Any]
    version: dict[str, str]
    score_mode: str
    celltypes: dict[str, CelltypeModel] = field(default_factory=dict)

    @property
    def normalize(self) -> str:
        return self.params["normalize"]

    @property
    def layer(self) -> str:
        return self.params["layer"]

    def idc_config(self) -> IDCConfig:
        return IDCConfig.from_mapping(self.config)

    def model_input(self, adata, celltype: str, fold: int | str = "full"):
        """AnnData of the low-level input for ``fold``: normalized ``layers[layer]`` restricted to that state's genes."""
        import anndata as ad
        import pandas as pd

        genes = list(self.celltypes[celltype].genes(fold))
        if self.layer not in adata.layers:
            raise KeyError(f"layer {self.layer!r} is absent from adata.layers")
        X = normalize_counts(adata.layers[self.layer], self.normalize)
        idx = pd.Index(adata.var_names.astype(str)).get_indexer(genes)
        if np.any(idx < 0):
            raise ValueError("adata lacks genes the model was fitted on")
        return ad.AnnData(X[:, idx], obs=pd.DataFrame(index=adata.obs_names.astype(str)),
                          var=pd.DataFrame(index=pd.Index(genes)))

    def predict(self, adata, celltype: str, fold: int | str = "full") -> np.ndarray:
        """IDC score of every cell of ``adata`` under the full model (``fold="full"``) or fold ``fold``.

        ``adata`` must hold raw counts in the layer used for fitting; pass only cells of ``celltype``.
        """
        state = self.celltypes[celltype].state(fold)
        probabilities, _, _ = predict_compact_state(state, self.model_input(adata, celltype, fold), config=self.idc_config())
        return np.asarray(probabilities.disease_like_probability, dtype=np.float64)


def save(model: IDCModel, path: str | Path) -> Path:
    """Write ``model`` to a new directory ``path`` (``model.json`` plus one compact state per cell type and fold)."""
    root = Path(path)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} exists and is not empty")
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, (name, ct) in enumerate(model.celltypes.items()):
        sub = f"celltype_{i:03d}"
        save_compact_state(ct.full, root / sub / "full")
        for k, state in ct.folds.items():
            save_compact_state(state, root / sub / f"fold_{k:03d}")
        entries.append({"celltype": name, "directory": sub, "folds": sorted(ct.folds),
                        "fold_donors": {str(k): list(v) for k, v in ct.fold_donors.items()}})
    meta = {"schema_version": MODEL_SCHEMA, "params": model.params, "config": model.config, "version": model.version,
            "score_mode": model.score_mode, "celltypes": entries}
    (root / "model.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return root


def load(path: str | Path) -> IDCModel:
    """Read a model written by :func:`save`; warns when the recorded software versions differ from the current ones."""
    root = Path(path)
    meta = json.loads((root / "model.json").read_text())
    if meta.get("schema_version") != MODEL_SCHEMA:
        raise ValueError("unsupported IDC model schema")
    current = software_versions()
    differing = {k: (v, current.get(k)) for k, v in meta["version"].items() if current.get(k) != v}
    if differing:
        warnings.warn(f"model was saved with different software versions (saved, current): {differing}", stacklevel=2)
    celltypes = {}
    for e in meta["celltypes"]:
        sub = root / e["directory"]
        celltypes[e["celltype"]] = CelltypeModel(
            celltype=e["celltype"], full=load_compact_state(sub / "full"),
            folds={int(k): load_compact_state(sub / f"fold_{int(k):03d}") for k in e["folds"]},
            fold_donors={int(k): tuple(v) for k, v in e["fold_donors"].items()})
    return IDCModel(params=meta["params"], config=meta["config"], version=meta["version"],
                    score_mode=meta["score_mode"], celltypes=celltypes)
