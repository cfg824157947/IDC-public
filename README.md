# IDC — Identification of Disease-associated Cells

IDC identifies disease-associated cellular states in case–control single-cell data
using donor-balanced within-donor covariance contrasts and positive–unlabeled
(PU) learning. It provides cell scores, donor burden summaries, unsigned gene
contribution scores, and a separate within-donor differential-expression test.

## System requirements

- **Operating system:** tested on Linux (x86_64). IDC is pure Python with no
  compiled extensions of its own; macOS and Windows have not been tested.
- **Python:** 3.10 or newer.
- **Dependencies** (installed automatically; minimum versions from `pyproject.toml`):
  numpy ≥ 1.23, scipy ≥ 1.11, pandas ≥ 1.5, scikit-learn ≥ 1.2, anndata ≥ 0.9,
  threadpoolctl ≥ 3, PyYAML ≥ 6, matplotlib ≥ 3.6. The tests need pytest ≥ 7.
  The tests also pass with exactly these minimum versions (on Python 3.10), and the
  PU classifier gives the same coefficients with every scikit-learn version tested
  (1.2 to 1.10).
- **Hardware:** a standard desktop or laptop. No GPU is needed: everything,
  including the demo and the tests, runs on the CPU. (An optional PyTorch backend,
  `pip install -e '.[gpu]'`, exists for the low-level functions; it was not used
  for the tests below.)

## Installation

Install the release candidate directly from GitHub:

```bash
pip install "git+https://github.com/cfg824157947/IDC-public.git@v0.2.0-rc1"
```

Or, from a clone of this repository:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
python -m pytest            # optional: run the test suite (about one minute)
```

The distribution name is `idc-singlecell`; import it as `idc`. IDC is not
published on PyPI.

Installation time: about 30 seconds in a new virtual environment on a desktop
computer with a broadband connection (measured 23 s with Python 3.10 and 32 s with
Python 3.12, including the download of all dependencies). It is longer on slow
connections.

## Tests

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

For v0.2.0-rc1 the full test suite (151 tests) passed in about 50 seconds on
Linux x86_64 with Python 3.12.12, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2,
scikit-learn 1.10.0, anndata 0.13.5, matplotlib 3.11.2, threadpoolctl 3.8.0,
PyYAML 6.0.5 and pytest 9.2.0. The tests use synthetic data only.
`tests/test_within_donor_dl.py` checks the within-donor DerSimonian–Laird test
against a stored baseline (`tests/data/dl_core_baseline.json`).

## Demo

```bash
python examples/quickstart.py                 # writes to example_output/quickstart
python examples/quickstart.py my_output_dir   # or to a directory of your choice
```

The demo simulates raw counts for 3,000 cells and 40 genes: two cell types
(Neuron, Glia), five control, five case and two prodromal ("Pre") donors. It then
runs the whole workflow: `idc.tl.fit` (leave-one-donor-out), the cell-type
summary, the embedding, gene contributions, the within-donor test for Neuron,
and saving the model.

Run time: about 5 seconds on a desktop computer (measured 4–6 s).

Expected output. After progress lines (on standard error), the script prints the
cell-type summary:

```
celltype status  auroc    mwu_p
    Glia     ok    1.0 0.003968
  Neuron     ok    1.0 0.003968
Outputs written to example_output/quickstart
```

(In the simulation every case donor scores above every control donor, so AUROC is
1 and the exact one-sided Mann–Whitney P is 1/252 for 5 vs 5 donors.) The output
directory contains:

- tables: `celltype_summary.tsv`, `donor_burden.tsv`, `cell_scores.tsv`,
  `gene_contributions_Neuron.tsv`, `de_Neuron.tsv`;
- figures: `celltype_summary.png`, `embedding_Neuron.png`,
  `gene_contributions_Neuron.png`, `volcano_Neuron.png`;
- `model/`: the fitted model (`idc.load("…/model")` reads it back);
- `quickstart.h5ad`: the AnnData with the results written by IDC —
  `obs`: `idc_score`, `idc_score_full`, `idc_fold`, `idc_role`;
  `obsm`: `X_idc`; `varm`: `idc_contribution`, `idc_loading_1`, `idc_loading_2`;
  `uns["idc"]`: `params`, `config`, `version`, `score_mode`, `celltype_summary`,
  `donor_burden`, `folds`, `pu_diagnostics`, `de`, `de_donor`, `de_info`.

## Usage

### Typical workflow

```python
import idc

# adata: all cells; raw counts in adata.layers["counts"];
# obs columns "donor", "condition" and "celltype"
model = idc.tl.fit(adata, donor_key="donor", condition_key="condition",
                   case="AD", control="Control", celltype_key="celltype",
                   mode="lodo", return_model=True)

# results
idc.get.celltype_summary(adata)                 # which cell types separate case from control donors
idc.get.donor_burden(adata, celltype="Microglia")
idc.get.gene_contributions(adata, celltype="Microglia")

# figures (each function returns a matplotlib Figure; save= writes a file)
idc.pl.celltype_summary(adata, save="celltype_summary.png")
idc.pl.embedding(adata, "Microglia", color=["idc_score", "condition"])
idc.pl.density_difference(adata, "Microglia")   # case minus control cell density
idc.pl.gene_contributions(adata, "Microglia")

# within-donor differential expression along the disease-like score
idc.tl.within_donor_test(adata, model, celltype="Microglia")
idc.get.de_results(adata, "Microglia")
idc.pl.volcano(adata, "Microglia")

# the fitted model is stored outside the AnnData
idc.save(model, "idc_model")
model = idc.load("idc_model")
adata.write_h5ad("results.h5ad")
```

`examples/quickstart.py` is a complete, runnable version of this workflow.

### Questions and functions

| Question | Function | Result |
|---|---|---|
| Which cells look disease-associated? | `idc.tl.fit` | `obs["idc_score"]` (held-out), `obs["idc_score_full"]` |
| How are cells arranged along the disease axes? | `idc.tl.fit`, `idc.pl.embedding`, `idc.pl.density_difference` | `obsm["X_idc"]` |
| How much disease-associated state does each donor carry? | `idc.get.donor_burden` | `uns["idc"]["donor_burden"]` |
| Which cell types are affected? | `idc.get.celltype_summary`, `idc.pl.celltype_summary` | `uns["idc"]["celltype_summary"]` (AUROC, Mann–Whitney P) |
| How did the PU iterations go? | `idc.get.pu_diagnostics` | `uns["idc"]["pu_diagnostics"]` (iterations, labels still changing, positive fraction) |
| Which genes define the disease axes? | `idc.get.gene_contributions`, `idc.pl.gene_contributions` | `varm["idc_contribution"]`, `varm["idc_loading_1"]`, `varm["idc_loading_2"]` |
| Which genes change, within patients, as cells become more disease-like? | `idc.tl.within_donor_test`, `idc.get.de_results`, `idc.pl.volcano` | `uns["idc"]["de"]`, `["de_donor"]`, `["de_info"]` |

All functions and arguments are listed in [docs/api.md](docs/api.md); parameter
defaults and the values used in the manuscript are in [docs/parameters.md](docs/parameters.md).

### Input requirements

- One AnnData object with all cells (cells × genes) and unique `var_names`.
- Raw integer counts in `adata.layers["counts"]` (another layer can be named with `layer=`).
  Normalization is chosen with `normalize=`: `"none"` (fit on counts, the
  real-data setting of the manuscript) or `"log1p_cp10k"`.
- `obs` columns with donor IDs (`donor_key`) and diagnosis (`condition_key`).
  Each donor has one condition. Cells whose condition is neither `case` nor
  `control` (for example a prodromal group) are not used for training; they are
  scored by the fold models (`idc_role="heldout_condition"`).
- An `obs` column of cell types (`celltype_key`); each cell type gets its own
  model. Pass `celltype_key=None` to treat all cells as one cell type (`"all"`).

### Things to keep in mind

- **Use held-out scores for evaluation.** With `mode="lodo"` (default) or
  `"kfold"`, every case/control donor is scored by a model that did not see it,
  and genes are selected on the training donors of each fold. `idc_score_full`
  comes from a model trained on all donors; use it for description (embedding,
  gene contributions), not to judge separation. Plotting or testing with full
  scores issues a warning.
- **Scores are not calibrated probabilities.** The score is the PU classifier
  output in [0, 1]. A 0.5 cutoff is used operationally (for example, the
  within-donor test needs cells on both sides of it); it is not a diagnostic threshold.
- **Do not compare embeddings across cell types.** `obsm["X_idc"]` and the
  loadings come from a separate model per cell type, so axes have different
  meanings; `idc.pl.embedding` always draws one cell type.
- **Donor numbers.** Each fold must meet the PU support conditions (by default
  at least 3 donors per group among the training donors). With LODO this means
  in practice at least 4 case and 4 control donors per cell type. Cell types
  that do not meet the conditions are skipped with a warning and the reason is
  kept in `celltype_summary`.
- **Within-donor test.** It uses the case-donor cells only, and needs at least
  two case donors with 20 cells above and 20 below score 0.5 (adjustable). Use
  `DL_p` / `DL_BH`; the `v2_*` columns are auxiliary. Details:
  [docs/within_donor_test.md](docs/within_donor_test.md).

### Low-level API (advanced)

The high-level functions are built on the manuscript functions, which remain
available: `fit_idc`, `transform_cells`, `fit_pu`, `predict_pu`, `score_genes`,
the compact prediction state (`compact_state_from_fits`, `save_compact_state`,
`load_compact_state`, `predict_compact_state`) and
`idc.within_donor_dl.within_donor_test`. They expect the caller to choose the
expression source and transform explicitly and to arrange donor splits.
See `examples/quickstart_lowlevel.py` and `examples/heldout_de.py`.

### Reproducing the manuscript

See [docs/reproduction.md](docs/reproduction.md).

## Scope and reproducibility

The fitting and scoring modules come from the manuscript code. Since v0.1.0 they
have two compatibility changes that leave results unchanged under the defaults:
`pu.py` passes the L2 strength and the optimizer tolerance in the form that each
scikit-learn version expects (versions before 1.4 scale the tolerance differently;
with them, results now equal those of 1.4 and newer, which are unchanged),
and the within-donor DL test takes its fixed conditions as keyword arguments.
See [reproduction notes](docs/reproduction.md) and `provenance/sources.json`.

No restricted datasets, learned donor models, manuscript files, credentials,
large results, or third-party comparator source code are included. Real datasets
must be obtained through their providers and applicable access agreements.

## Citation

If you use IDC, please cite:

Fengge Chang and Zhana Duren. Contrasting within-donor gene covariation identifies
disease-associated cells and genes in case–control single-cell studies.
*bioRxiv* (2026). https://doi.org/10.64898/2026.11.06.764894

```bibtex
@article{chang2026idc,
  title   = {Contrasting within-donor gene covariation identifies disease-associated
             cells and genes in case--control single-cell studies},
  author  = {Chang, Fengge and Duren, Zhana},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.11.06.764894},
  url     = {https://doi.org/10.64898/2026.11.06.764894}
}
```

## License and release status

MIT License, copyright (c) 2026 Fengge Chang and IDC contributors. See [LICENSE](LICENSE).
Dependencies retain their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Version: v0.2.0-rc1 (release candidate). Repository: https://github.com/cfg824157947/IDC-public
