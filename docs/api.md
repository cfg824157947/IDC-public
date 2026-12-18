# High-level API

`import idc` gives `idc.tl` (fitting and tests), `idc.get` (tables), `idc.pl`
(figures) and `idc.save` / `idc.load` (fitted models). Results are written into
the AnnData object; fitted models are kept outside it. Parameter defaults and the
manuscript values are in [parameters.md](parameters.md).

## `idc.tl.fit`

```python
idc.tl.fit(adata, *, donor_key, condition_key, case, control, celltype_key,
           celltypes=None, normalize="none", exclude_genes=DEFAULT_EXCLUDE,
           min_cpm=1.0, layer="counts", mode="lodo", n_splits=5,
           pu_max_iter=None, pu_support=None, config=None, n_jobs=1,
           return_model=False, copy=False)
```

Fits one model per cell type and writes held-out cell scores.

| Argument | Default | Meaning |
|---|---|---|
| `donor_key`, `condition_key` | required | `obs` columns with donor IDs and diagnosis. Each donor must have one condition; missing values are an error. |
| `case`, `control` | required | Values of `condition_key` for the disease and control groups; both must occur. Other conditions are scored but not used for training. |
| `celltype_key` | required | `obs` column of cell types; `None` treats all cells as one cell type named `"all"`. |
| `celltypes` | `None` (all) | Cell types to fit. |
| `normalize` | `"none"` | `"none"`: raw counts. `"log1p_cp10k"`: log1p(1e4 × count / cell total over all genes). |
| `exclude_genes` | `^(MT-.*\|RP[LS]\d+[ALXY]{0,2}\d*)$` | Regular expression (`re.search`) or list of names excluded from fitting; `None` excludes nothing. |
| `min_cpm` | `1.0` | Keep genes whose mean donor-pseudobulk CPM (raw counts, donors weighted equally) over the training donors of each fold is greater than this; `None` keeps all. |
| `layer` | `"counts"` | Layer with raw counts. A missing layer raises `KeyError`; negative or non-integer values raise `ValueError`. |
| `mode`, `n_splits` | `"lodo"`, `5` | `"lodo"`: one fold per case/control donor (ordered by donor ID). `"kfold"`: `GroupKFold(n_splits)` over case/control cells grouped by donor, no shuffling. `"full"`: no folds. |
| `pu_max_iter`, `pu_support` | `None` | Override `config.pu.max_iter` and keys of `config.pu.support`. |
| `config` | `None` | `IDCConfig` or mapping for `IDCConfig.from_mapping`. Its `data` section is set by `fit`; values that are also given by individual arguments are overridden by them with a warning. |
| `n_jobs` | `1` | Threads used for the folds of a cell type. |
| `return_model`, `copy` | `False` | Return the `IDCModel`, and/or write into a copy. |

Returns `None`; the copy if `copy=True`; the model if `return_model=True`;
`(copy, model)` if both.

For each cell type: folds are made over case/control donors; in each fold genes
are selected on the training donors, the low-level functions are run on the
training cells (`fit_idc` → `transform_cells` → `fit_pu`), and the held-out
donors are predicted. Cells of other conditions get the mean prediction of all
fold models. A full model on all case/control donors is always fitted. A cell
type is skipped (warning, `status="failed"` with a `reason`) when the full model
or any fold fails, for example when PU support is not met.

Writes:

| Location | Content |
|---|---|
| `obs["idc_score"]` | Held-out score (equal to the full score with `mode="full"`); NaN outside fitted cell types. |
| `obs["idc_score_full"]` | Full-model score. |
| `obs["idc_fold"]` | Fold that predicted the cell (`Int64`); `<NA>` for full mode, other conditions and non-target cells. |
| `obs["idc_role"]` | `train`, `heldout_condition` or `not_target` (other or skipped cell types). |
| `obsm["X_idc"]` | Full-model cell scores (the PU input coordinates), one column per IDC axis; NaN outside fitted cell types. Axes differ between cell types. |
| `varm["idc_loading_1"]`, `["idc_loading_2"]` | Gene loadings (Theta) per cell type (columns); NaN for genes the model did not use. |
| `varm["idc_contribution"]` | Gene contribution score `Σ_j |Θ_gj u_j|` per cell type. |
| `uns["idc"]["params"]`, `["config"]` | Call arguments and resolved `IDCConfig`, as JSON strings (use `idc.get.params` / `idc.get.config`). |
| `uns["idc"]["version"]` | Versions of idc, numpy, scipy, scikit-learn and anndata. |
| `uns["idc"]["score_mode"]` | `"lodo"`, `"kfold"` or `"full"`. |
| `uns["idc"]["celltype_summary"]` | One row per cell type: `celltype, status, reason, n_donors_case, n_donors_control, n_donors_heldout_condition, n_cells, n_genes, auroc, mwu_U, mwu_p, test, score_mode, pu_status`. `auroc` and the one-sided Mann–Whitney test (case > control; exact without ties) use held-out donor burden. |
| `uns["idc"]["donor_burden"]` | `celltype, donor, condition, role, n_cells, burden, burden_full` (mean scores per donor). |
| `uns["idc"]["folds"]` | `celltype, fold, donor, condition` (held-out donors of each fold). |

## `idc.tl.within_donor_test`

```python
idc.tl.within_donor_test(adata, model, *, celltype, score=None, test_genes=None,
                         n_bins=6, threshold=0.5, min_cells_per_state=20,
                         min_total=3, min_samples_nonzero=2, min_donors=2,
                         layer="counts", copy=False)
```

Within-donor differential expression along the IDC score for one cell type,
using the case-donor cells only (see [within_donor_test.md](within_donor_test.md)).

| Argument | Default | Meaning |
|---|---|---|
| `model` | required | The `IDCModel` from the `idc.tl.fit` call that wrote `adata` (checked). |
| `celltype` | required | A fitted cell type. |
| `score` | `None` | `None` follows `score_mode`; `"heldout"`: `obs["idc_score"]` with leave-gene-out scores from the fold model that held out each donor; `"full"`: `obs["idc_score_full"]` and the full model (warns). |
| `test_genes` | `None` | Default: genes whose mean donor-pseudobulk CPM over the case and control donors of the cell type is greater than the `min_cpm` of `fit`. `exclude_genes` is not applied. |
| `n_bins`, `threshold`, `min_cells_per_state`, `min_total`, `min_samples_nonzero`, `min_donors` | 6, 0.5, 20, 3, 2, 2 | Conditions of the low-level test; see [parameters.md](parameters.md). |
| `layer`, `copy` | `"counts"`, `False` | Raw-count layer; write into a copy and return it. |

Writes `uns["idc"]["de"]` (`celltype, gene, DL_log2, DL_SE_log2, DL_z, DL_p,
DL_BH, delta_log2, n_donors_fit, I2, tested, v2_log2FC, v2_BH`),
`uns["idc"]["de_donor"]` (`celltype, gene, donor, log2_effect, score_range`) and
`uns["idc"]["de_info"][celltype]` (donors, `n_donors`, `delta_factor`, the score
used and `score_mode`, the model behind each donor's leave-gene-out scores, the
test conditions, the number of test genes, and auxiliary-model information).
Rerunning a cell type replaces its rows. Errors of the low-level test are
re-raised with the same type and the cell type in the message.

## `idc.get`

All functions only read.

| Function | Returns |
|---|---|
| `idc.get.params(adata)` | Arguments of the `idc.tl.fit` call (dict). |
| `idc.get.config(adata)` | Resolved `IDCConfig` as a dict. |
| `idc.get.celltype_summary(adata)` | `uns["idc"]["celltype_summary"]`. |
| `idc.get.donor_burden(adata, celltype=None, score=None)` | Donor burden table; `score="full"` puts the full-model burden in `burden`. |
| `idc.get.gene_contributions(adata, celltype, n_top=None)` | `gene, contribution, loading_1, loading_2, rank`, sorted by contribution (genes used by the model only). |
| `idc.get.subset(adata, celltype, *, include_heldout_condition=True)` | View of the cells of `celltype` with IDC coordinates. |
| `idc.get.de_results(adata, celltype=None, tested_only=True)` | `uns["idc"]["de"]`, by default only rows with `tested`. |

## `idc.pl`

Matplotlib figures (`matplotlib.figure.Figure`); `save=` writes the figure to a path.

```python
idc.pl.celltype_summary(adata, celltypes=None, score=None, *, kind="auto",
                        max_box_celltypes=6, ncols=3, save=None)
```
Box plots and donor points of burden by condition (control, other conditions,
case) with AUROC and Mann–Whitney P per cell type; with more than
`max_box_celltypes` fitted cell types (or `kind="auroc"`), one row per cell type
with AUROC coloured by -log10 P. Skipped cell types are noted. Full-model scores
(`score="full"` or `mode="full"`) give a warning.

```python
idc.pl.embedding(adata, celltype, color="idc_score", *, rotate=True, hist=False,
                 layer="counts", max_cells=None, random_state=0, ncols=3,
                 point_size=None, save=None)
```
Cells of one cell type on `obsm["X_idc"]` (a cell type is required; axes differ
between cell types). `color`: `obs` column or gene (log1p CP10k of `layer`), or a
list for several panels. `rotate=True` centres and rotates the displayed cells
by SVD (axes "IDC 1", "IDC 2"). `hist=True` adds a histogram of `idc_score` by
condition. `max_cells` subsamples with `random_state`.

```python
idc.pl.volcano(adata, celltype, n_label=10, alpha=0.05, *, save=None)
```
`delta_log2` against -log10(`DL_BH`) for tested genes; `DL_BH < alpha` coloured
by direction; the `n_label` most significant genes are named.

```python
idc.pl.gene_contributions(adata, celltype, n_top=20, *, save=None)
```
Horizontal bars of the largest gene contribution scores.

## `idc.save` / `idc.load`

```python
idc.save(model, path)   # new or empty directory
model = idc.load(path)  # warns if software versions differ from those at saving
```

The directory holds `model.json` (call arguments, configuration, versions, folds)
and one compact prediction state per cell type and fold. `IDCModel.predict(adata,
celltype, fold="full")` scores cells with the full model or a fold model, from
the raw-count layer used for fitting.
