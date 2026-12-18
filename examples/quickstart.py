"""IDC quickstart with the high-level API on synthetic counts (no downloads; about a few seconds on a laptop).

Steps: idc.tl.fit (leave-one-donor-out) -> cell-type summary -> embedding -> within-donor test -> volcano -> idc.save.
Outputs (tables, figures and the fitted model) go to example_output/quickstart, or to the directory given as the
first command-line argument. Synthetic results are software checks, not manuscript performance estimates.
"""
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import idc


def synthetic_data(seed=7):
    """Raw counts for two cell types in 5 control, 5 case and 2 'Pre' donors (Pre is scored but not used to train).

    Half of the case cells (a quarter of the Pre cells) are in a disease-associated state that raises genes 0-7 in
    cell type Neuron and genes 8-15 in cell type Glia.
    """
    rng = np.random.default_rng(seed)
    genes = [f"gene{i}" for i in range(38)] + ["MT-CO1", "RPL13"]
    affected_genes = {"Neuron": slice(0, 8), "Glia": slice(8, 16)}
    blocks, obs = [], []
    for prefix, condition, n_donors, share in [("H", "Control", 5, 0.0), ("D", "Case", 5, 0.5), ("P", "Pre", 2, 0.25)]:
        for d in range(n_donors):
            for celltype, n_cells in [("Neuron", 150), ("Glia", 100)]:
                mu = np.full((n_cells, len(genes)), 6.0) * rng.lognormal(0, 0.2, (1, len(genes)))
                affected = rng.random(n_cells) < share
                mu[np.ix_(affected, np.arange(len(genes))[affected_genes[celltype]])] *= 4.0
                blocks.append(rng.poisson(mu))
                obs += [{"donor": f"{prefix}{d}", "condition": condition, "celltype": celltype}] * n_cells
    counts = sparse.csr_matrix(np.vstack(blocks))
    adata = ad.AnnData(counts.astype(np.float32), obs=pd.DataFrame(obs, index=[f"cell{i}" for i in range(len(obs))]),
                       var=pd.DataFrame(index=genes))
    adata.layers["counts"] = counts
    return adata


def main(out=None):
    out = Path(out if out is not None else "example_output/quickstart")
    out.mkdir(parents=True, exist_ok=False)
    adata = synthetic_data()

    # 1. Fit one model per cell type; each case/control donor is scored by the model that held it out.
    model = idc.tl.fit(adata, donor_key="donor", condition_key="condition", case="Case", control="Control",
                       celltype_key="celltype", mode="lodo", return_model=True)

    # 2. Which cell types separate case from control donors (held-out donor burden)?
    summary = idc.get.celltype_summary(adata)
    summary.to_csv(out / "celltype_summary.tsv", sep="\t", index=False)
    idc.get.donor_burden(adata).to_csv(out / "donor_burden.tsv", sep="\t", index=False)
    adata.obs[["donor", "condition", "celltype", "idc_score", "idc_score_full", "idc_role"]].to_csv(
        out / "cell_scores.tsv", sep="\t")
    idc.pl.celltype_summary(adata, save=out / "celltype_summary.png")

    # 3. Cells of one cell type on its own IDC axes.
    idc.pl.embedding(adata, "Neuron", color=["idc_score", "condition", "gene0"], hist=True,
                     save=out / "embedding_Neuron.png")
    idc.get.gene_contributions(adata, "Neuron").to_csv(out / "gene_contributions_Neuron.tsv", sep="\t", index=False)
    idc.pl.gene_contributions(adata, "Neuron", n_top=15, save=out / "gene_contributions_Neuron.png")

    # 4-5. Genes that change as case-donor cells become more disease-like, within donors.
    idc.tl.within_donor_test(adata, model, celltype="Neuron")
    idc.get.de_results(adata, "Neuron").to_csv(out / "de_Neuron.tsv", sep="\t", index=False)
    idc.pl.volcano(adata, "Neuron", n_label=8, save=out / "volcano_Neuron.png")

    # 6. Save the fitted model (separately from the AnnData) and the annotated AnnData.
    idc.save(model, out / "model")
    adata.write_h5ad(out / "quickstart.h5ad")
    print(summary[["celltype", "status", "auroc", "mwu_p"]].to_string(index=False))
    print(f"Outputs written to {out}")
    return adata, model


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
