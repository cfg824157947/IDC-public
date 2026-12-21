# Parameters

User-adjustable parameters of the high-level API, their package defaults, and the
values used in the manuscript analyses. "Low-level" refers to the
`IDCConfig`-based functions (`fit_idc`, `fit_pu`, ...) and
`idc.within_donor_dl.within_donor_test`. "not recorded" means the manuscript
analysis records do not state a value.

## Model fitting (`idc.tl.fit`)

| Parameter | Meaning | Package default | Manuscript simulation | Manuscript real data |
|---|---|---|---|---|
| `mode`, `n_splits` | How held-out scores are made: one fold per donor (`"lodo"`), `GroupKFold` by donor (`"kfold"`), or none (`"full"`) | `"lodo"`; `n_splits=5` (kfold only) | `"kfold"`, 5 folds | `"lodo"` |
| `config.method.n_components` | Number of eigenvectors (IDC axes), those of the largest eigenvalues | 2 (low-level: 2) | 2 | 2 |
| `normalize` (low-level: `data.expression_source`, `data.upstream_transform`) | Scale of the expression given to the model | `"none"` (raw counts). Low-level: no default, must be set | log1p(CP10k), computed before IDC and passed with an identity transform | raw counts (identity) |
| `exclude_genes` (low-level: no gene exclusion) | Genes left out of fitting (regular expression or list). They remain testable in the within-donor test | `^(MT-.*\|RP[LS]\d+[ALXY]{0,2}\d*)$`. Low-level: none. `RPLP0/1/2` and `RPSA` do not match and are kept | not recorded | `^(MT-.*\|RP[LS]\d+[ALXY]{0,2}\d*)$` (`RPLP0/1/2`, `RPSA` kept) |
| `min_cpm` | Keep genes whose mean donor-pseudobulk CPM over the training donors is greater than this value | 1.0 (computed per fold). Low-level: no CPM filter | not recorded | 1 (per fold, training donors) |
| `pu_max_iter` (`config.pu.max_iter`) | Maximum PU iterations; the iterations stop earlier if no label changes, and the classifier is refitted once more at the end in both cases. `idc.get.pu_diagnostics` shows the iterations used and the labels still changing ([api.md](api.md#pu-diagnostics)) | 5 | 5 | 5 |
| `config.pu.logistic.*` | PU logistic regression | L2 penalty, `C=1.0`, `solver="lbfgs"`, `max_iter=2000`, `tol=1e-4`; donor-balanced, equal-class sample weights. Only L2 and lbfgs are accepted | same | same |
| `pu_support` (`config.pu.support.*`) | PU support conditions; a cell type (or any fold) that fails them is skipped | `minimum_donors_per_class=3`, `minimum_cells_per_donor=10`, `minimum_cells_per_class=20`, `minimum_positives_per_case_donor=5` | 3 / 10 / 20 / 5 | 3 / 10 / 20 / 5 |
| Minimum cells per donor | Donors with fewer cells than `pu_support["minimum_cells_per_donor"]` are left out of PU training (they are still scored); there is no separate argument | 10 | not recorded | 10 in the prefrontal cortex data; not recorded for the islet data |

`n_jobs` (default 1: fits run one after another, each using all cores) and
`verbose` (default `True`: progress lines) do not change the results beyond
floating-point rounding; see [api.md](api.md#run-time-and-memory).

Rough time with `n_jobs=1` on a 12-core desktop computer: 25 s per fit and 5.6 min
for LODO with 12 donors (22,596 cells, 11,587 genes). Only the eigenvectors that
are used are computed; with fewer than 500 genes or close eigenvalues the full
decomposition is used instead, see [api.md](api.md#eigendecomposition).

With `mode="lodo"`, every fold must meet `minimum_donors_per_class` among its
training donors, so the default needs at least 4 case and 4 control donors per
cell type.

## Within-donor test (`idc.tl.within_donor_test`)

| Parameter | Meaning | Package default | Manuscript simulation | Manuscript real data |
|---|---|---|---|---|
| `n_bins` | Rank bins of the cell score per donor (at least 3) | 6 | 6 | 6 |
| `threshold`, `min_cells_per_state` | A case donor is used only with at least `min_cells_per_state` cells strictly above and as many strictly below `threshold` (original score); fewer than two such donors is an error | 0.5, 20 | 0.5, 20 | 0.5, 20 |
| `min_total`, `min_samples_nonzero` | Per-donor fit of a gene: bin counts sum to at least `min_total` and are nonzero in at least `min_samples_nonzero` bins (also applied to the auxiliary joint model) | 3, 2 | 3, 2 | 3, 2 |
| `min_donors` | A gene is tested only with at least this many fitted donors | 2 | 2 | 2 |
| `test_genes` | Genes to test | Mean donor-pseudobulk CPM over the case and control donors of the cell type greater than the `min_cpm` of `fit`; `exclude_genes` is not applied, so more genes are tested than the model uses (`in_projection` in `idc.get.de_results`) | not recorded | mitochondrial and ribosomal-protein genes kept; other rules not recorded |
