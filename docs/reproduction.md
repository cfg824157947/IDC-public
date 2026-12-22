# Manuscript implementation and reproduction

The README and the package docstring use the name Identification of
Disease-associated Cells.

`provenance/sources.json` records where each imported file came from and its
SHA-256 hash. The origins are in the original analysis workspace (not included);
the installable core does not depend on it. The hashes in `provenance/`
(`sources.json`, `release_files.sha256`) and the counts in `release_audit.json`
and `validation.json` record the v0.1.0 import; files have since been modified
(entries marked `"modified_since_import": true` in `sources.json`).

`reproduction/original/` retains the final real-data runner of the
within-donor DerSimonian–Laird (DL) test and its class selector for inspection,
not as a portable command: they depend on the original analysis workspace (not
included). Only their docstrings were generalized. Use `idc.within_donor_dl`
for portable execution.

Scientific source families:
- IDC covariance/projection/PU/scoring: the research code used for the manuscript analyses.
- NB dispersion/leave-gene-out helpers (`src/idc/within_donor_nb.py`): the
  original analysis workspace (not included).
- Final donor-specific regression and within-donor DerSimonian–Laird pooling
  (`src/idc/within_donor_dl.py`): extracted from the final run script of the
  original analysis workspace (not included), retained as
  `reproduction/original/dl_run.py`.
- Real-data fitting gene exclusions: reproduction/gene_filter.py (MT-, cytosolic
  RPL/RPS exclusions, preserving nuclear respiratory-chain and MRPL/MRPS genes).

Fitting genes and DE testing genes are distinct. For the paper, fitting used
GENCODE v44 protein-coding genes with mean training-donor pseudobulk CPM > 1,
then applied the exclusion rules. This preparation is not automatically performed
by fit_idc; provide the intended fitting-gene matrix explicitly. DE uses raw counts
and its separate gene universe, not only the fitting genes.

T2D: RNA component of GSE200044, Wang et al. (2023). AD: Liu et al. (2025)
ROSMAP multi-region data, subject to provider access conditions. No patient data
are redistributed. Pathway files and comparator tools are not bundled.

This package provides the core method and a runnable synthetic example; it does
not claim one-command recreation of all manuscript figures. Full experiment
manifests, comparator dependencies, data downloads, and plotting campaigns are
separate from this software release candidate. Paper-specific fitting and test
settings must be matched when reproducing published numerical results.
