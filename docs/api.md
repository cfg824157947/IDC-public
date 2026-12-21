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
           return_model=False, copy=False, verbose=True)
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
| `n_jobs` | `1` | Number of fits (folds and full model) of a cell type that run at the same time, in threads. Little faster than 1 and needs more memory; see [Run time and memory](#run-time-and-memory). Results agree up to floating-point rounding. |
| `return_model`, `copy` | `False` | Return the `IDCModel`, and/or write into a copy. |
| `verbose` | `True` | Log one line per finished fit; see [Progress messages](#progress-messages). |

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
| `uns["idc"]["celltype_summary"]` | One row per cell type: `celltype, status, reason, n_donors_case, n_donors_control, n_donors_heldout_condition, n_cells, n_genes, auroc, mwu_U, mwu_p, test, score_mode`. `auroc` and the one-sided Mann–Whitney test (case > control; exact without ties) use held-out donor burden. |
| `uns["idc"]["donor_burden"]` | `celltype, donor, condition, role, n_cells, burden, burden_full` (mean scores per donor). |
| `uns["idc"]["folds"]` | `celltype, fold, donor, condition` (held-out donors of each fold). |
| `uns["idc"]["pu_diagnostics"]` | Numbers about the PU iterations, one row per cell type and fit; see [`idc.get.pu_diagnostics`](#pu-diagnostics). |

## `idc.tl.within_donor_test`

```python
idc.tl.within_donor_test(adata, model, *, celltype, score=None, test_genes=None,
                         n_bins=6, threshold=0.5, min_cells_per_state=20,
                         min_total=3, min_samples_nonzero=2, min_donors=2,
                         layer="counts", copy=False, verbose=True)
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
| `verbose` | `True` | Log the progress; see [Progress messages](#progress-messages). |

Writes `uns["idc"]["de"]` (`celltype, gene, DL_log2, DL_SE_log2, DL_z, DL_p,
DL_BH, delta_log2, n_donors_fit, I2, tested, v2_log2FC, v2_BH`),
`uns["idc"]["de_donor"]` (`celltype, gene, donor, log2_effect, score_range`) and
`uns["idc"]["de_info"][celltype]` (donors, `n_donors`, `delta_factor`, the score
used and `score_mode`, the model behind each donor's leave-gene-out scores, the
test conditions, the number of test genes, and auxiliary-model information).
Rerunning a cell type replaces its rows. Errors of the low-level test are
re-raised with the same type and the cell type in the message.

## Progress messages

With `verbose=True` (default) `idc.tl.fit` logs one line when each fit finishes,
also with `n_jobs > 1`, and `idc.tl.within_donor_test` one line per donor:

```
Beta: 22596 cells, 12 case/control donors; 13 fits (full model + 12 folds), n_jobs=1
Beta: fit 1/13 (full model) done in 23.4 s
Beta: fit 2/13 (held-out donor case1) done in 23.1 s
```

`k/13` counts finished fits; it is not the fold number in `obs["idc_fold"]`. The
lines are `INFO` records of the `logging` logger `"idc"`. If logging is not
configured they go to `sys.stderr`; otherwise your handlers receive them.
`verbose=False` turns them off; warnings about skipped cell types remain.

## Run time and memory

With G fitted genes, most of the time of a fit goes into the gene covariances
(grows as cells × G²). LODO runs one fit per case/control donor plus the full
model, for each cell type. Measured on synthetic data (6 + 6 donors) on a 12-core
(24-thread) desktop computer with OpenBLAS:

| Data | Step | Time | Peak memory |
|---|---|---|---|
| 22,596 cells, 11,587 genes | one fit | 25 s (covariances 74%, eigenvectors 12%) | 8.3 GB |
| same | LODO, 13 fits, `n_jobs=1` | 5.6 min | 8.3 GB |
| same | `within_donor_test` (6 case donors) | 21 s | |
| 4,800 cells, about 2,800 genes | LODO, 13 fits, `n_jobs=1` | 14 s | 0.8 GB |
| same | `n_jobs=4` | 12 s; 11 s with 6 BLAS threads | 2.1 GB |
| same | `n_jobs=8` | 12 s; 13 s with 3 BLAS threads | 3.4 GB |

A fit that needs the full [eigendecomposition](#eigendecomposition) takes about
100 s longer at the larger size, and more memory (11.6 GB).

The linear algebra of a single fit already uses all cores, so `n_jobs > 1` helped
little here. Each parallel fit needs its own working memory, about `60 * G**2`
bytes (8 GB for 11,600 genes; `80 * G**2` with the full eigendecomposition).
If you try `n_jobs > 1`, divide the cores among the fits by limiting the BLAS
threads:

```python
from threadpoolctl import threadpool_limits

with threadpool_limits(limits=4):      # 16 cores / n_jobs=4
    idc.tl.fit(adata, ..., n_jobs=4)
```

`python benchmarks/bench_fit.py stages` and `python benchmarks/bench_fit.py lodo`
repeat these measurements on your computer (`--help` lists the sizes).

### Eigendecomposition

Only the `n_components` (2) algebraically largest eigenvalues of the G × G contrast
matrix and their eigenvectors are used, so from 500 genes on only these are
computed (`scipy.sparse.linalg.eigsh`, `which="LA"`, `tol=0`, fixed start vector).
The sign of each eigenvector is fixed by making its largest-magnitude loading
positive. The full decomposition (`numpy.linalg.eigh`) is used instead when

- the matrix has fewer than 500 genes (`reason`: `"few_genes"`);
- a selected eigenvalue and the next one differ by less than 10⁻³ of the
  Frobenius norm of the matrix (`"close_eigenvalues"`), because close eigenvalues
  amplify rounding errors in the eigenvectors;
- the iterations do not converge (`"not_converged"`), or the matrix is zero or
  not finite (`"zero_or_nonfinite_matrix"`);
- the low-level functions run on a GPU (`"gpu_backend"`).

Both give the same loadings and scores up to rounding. Every fitted state
records the method, the reason and the relative gap, also after `idc.save`:

```python
model.celltypes["Beta"].full.provenance["execution"]["eigen_solver"]
# {'method': 'eigsh', 'reason': None, 'relative_gap': 0.104}
```

`model.celltypes["Beta"].folds[k]` holds the state of fold `k`. Models saved by
earlier versions can be loaded; they have no such record.

The dispersion fits of the within-donor test stop at a fixed step size, so
rounding differences in the scores (another number of BLAS threads, another BLAS
library) can change the DE values of a few genes by a relative 10⁻⁷ to 10⁻⁶.

## `idc.get`

All functions only read.

| Function | Returns |
|---|---|
| `idc.get.params(adata)` | Arguments of the `idc.tl.fit` call (dict). |
| `idc.get.config(adata)` | Resolved `IDCConfig` as a dict. |
| `idc.get.celltype_summary(adata)` | `uns["idc"]["celltype_summary"]`. |
| `idc.get.donor_burden(adata, celltype=None, score=None)` | Donor burden table; `score="full"` puts the full-model burden in `burden`. |
| `idc.get.gene_contributions(adata, celltype, n_top=None)` | `gene, contribution, loading_1, loading_2, rank`, sorted by contribution (genes used by the full model's projection only). |
| `idc.get.pu_diagnostics(adata, celltype=None)` | Numbers about the PU iterations per cell type and fold; see below. `adata` can also be an `IDCModel`. |
| `idc.get.subset(adata, celltype, *, include_heldout_condition=True)` | View of the cells of `celltype` with IDC coordinates. |
| `idc.get.de_results(adata, celltype=None, tested_only=True)` | `uns["idc"]["de"]`, by default only rows with `tested`, plus the column `in_projection`; see below. |

### PU diagnostics

In each PU iteration the classifier is refitted and the case cells are labelled
positive or negative again. The iterations end when no label changes, or after
`pu_max_iter` iterations (default 5); the classifier is then fitted once more on
the last labels. `idc.get.pu_diagnostics` reports what happened, without
judging it: how many changing cells are acceptable depends on the data.
Reaching the limit is not an error and gives no warning.

| Column | Meaning |
|---|---|
| `celltype`, `fold`, `heldout_donors` | The fit: `fold` is `"full"` or the fold number (as a string); `heldout_donors` lists the donors left out (comma-separated, empty for the full model). |
| `n_iterations`, `max_iterations` | Iterations done, and the limit. |
| `n_case_cells` | Case cells in PU training. Only their labels can change (control cells are always negative), so the fractions use this number. |
| `n_changed_first`, `n_changed_last`, `fraction_changed_last` | Cells whose label changed in the first and in the last iteration, and the latter divided by `n_case_cells`. |
| `n_added_last`, `n_removed_last` | Cells that became positive and negative in the last iteration. |
| `jaccard_last` | Overlap (Jaccard index) of the positive cells before and after the last iteration; 1 means identical. |
| `n_positive_initial`, `n_positive`, `fraction_positive` | Positive case cells at the start and at the end, and the latter divided by `n_case_cells`. |

To see whether more iterations matter for your data, compare the donor burden
after a second `idc.tl.fit` with a larger `pu_max_iter`.

The numbers are kept in the h5ad file and in models written by `idc.save`.
Results and models from earlier versions do not have them (`KeyError`); rerun
`idc.tl.fit`. Skipped cell types have no rows.

### Genes in `gene_contributions` and `de_results`

The two tables list different genes on purpose:

- `gene_contributions` has the genes in the projection of the full model: genes
  that pass `min_cpm` and `exclude_genes` and have a nonzero standard deviation
  in the control cells. Their number is `n_genes` in `celltype_summary`.
- `de_results` has the genes given to the within-donor test, by default all
  genes that pass `min_cpm`. `exclude_genes` is not applied, so mitochondrial
  and ribosomal-protein genes are tested although the model does not use them.
  `tested_only=False` also lists genes without enough fitted donors.

`in_projection` is true for the genes of `gene_contributions`:
`de[de.in_projection]` keeps only those. `DL_BH` is computed over all tested
genes and is not recomputed by this selection.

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
idc.pl.density_difference(adata, celltype, case=None, control=None, *, rotate=True,
                          trim=0.01, max_cells=20000, random_state=0, gridsize=200,
                          levels=30, vmax=None, cmap="mako", alpha=0.8,
                          point_color="#FF9A7A", point_size=None, save=None)
```
Where on the IDC coordinates cells of case donors are denser than cells of control
donors. A `scipy.stats.gaussian_kde` is fitted to the cells of each side (each
density integrates to 1; all cells have the same weight, so donors with more cells
count more), and filled contours show case minus control above the cells.

| Argument | Meaning |
|---|---|
| `case`, `control` | Conditions to compare; default: those given to `idc.tl.fit`. Cells of other conditions are neither drawn nor used for the densities. |
| `rotate` | Axes as in `idc.pl.embedding`. |
| `trim` | Fraction of cells with the lowest density left out of the display and the axis ranges. The densities still include them. |
| `max_cells`, `random_state` | Limit of cells per side used for the densities and drawn (random choice); `None`: all cells. |
| `gridsize`, `levels` | Grid points per axis and number of filled contours. |
| `vmax` | Colour range `-vmax` to `vmax`, 0 always in the middle; default: largest absolute difference. Use the same value to compare figures. |
| `cmap`, `alpha` | Colour map and opacity of the contours. `"mako"` is light where case cells are denser, `"mako_r"` is reversed; any matplotlib colour map works. |
| `point_color`, `point_size` | The cells, drawn below the contours. |

Run time grows with the number of cells: about 11 s for 30,000 cells (15,000 per
side) on a desktop computer, and 3 s with `max_cells=5000`.

The coordinates come from the full model, which was trained on the same donors,
so the figure is a description, not an evaluation of the case/control separation.

```python
idc.pl.volcano(adata, celltype, n_label=10, alpha=0.05, *, save=None)
```
`delta_log2` against -log10(`DL_BH`) for tested genes; `DL_BH < alpha` coloured
by direction; the `n_label` most significant genes are named.

```python
idc.pl.gene_contributions(adata, celltype, n_top=20, *, save=None)
```
Horizontal bars of the largest gene contribution scores.

## `idc.datasets.make_toy`

```python
idc.datasets.make_toy(*, n_donors_case=8, n_donors_control=8, n_cells_per_donor=300, n_genes=1000,
                      cell_types=("Beta", "Alpha"), affected_cell_type="Beta", de_fraction=0.05,
                      de_log2fc=1.5, affected_fraction=(0.1, 0.9), mean_shape=0.6, mean_scale=1.5,
                      celltype_log_sd=0.5, donor_log_sd=0.2, library_log_sd=0.3, nb_size=5.0,
                      case="case", control="control", seed=0)
```

A small synthetic case-control data set for tutorials and tests, drawn from random numbers only (no
downloads, no external parameters). Gene means are Gamma-distributed, with a log-normal factor per cell type
and gene and a log-normal batch factor per donor and gene applied to all cells of the donor; counts are
negative binomial. In `affected_cell_type` of each case donor, a fraction `U(*affected_fraction)` of the
cells is affected: the DE genes (`de_fraction`, half up, half down) change by `2**de_log2fc`. The other cell
types carry no disease effect and serve as negative controls. The same arguments and `seed` give identical
data. Results on toy data are software checks, not performance estimates.

Returns an AnnData with integer counts (CSR, int32) in `X` and `layers["counts"]`; `obs`: `donor`,
`condition`, `cell_type` and the truth `affected` (bool); `var` (genes `Gene0001`, ...): the truth `de`
(bool) and `de_direction` (+1, -1, 0); `uns["toy"]`: the arguments and each case donor's affected fraction.

## `idc.save` / `idc.load`

```python
idc.save(model, path)   # new or empty directory
model = idc.load(path)  # warns if software versions differ from those at saving
```

The directory holds `model.json` (call arguments, configuration, versions, folds)
and one compact prediction state per cell type and fold. `IDCModel.predict(adata,
celltype, fold="full")` scores cells with the full model or a fold model, from
the raw-count layer used for fitting.
