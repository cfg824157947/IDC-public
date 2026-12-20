import numpy as np
import pandas as pd
import anndata as ad

from idc.config import IDCConfig


def tiny_adata(seed=41):
    rng = np.random.default_rng(seed)
    rows = []
    obs = []
    for condition, prefix in (("Healthy", "H"), ("Disease", "D")):
        for donor_idx in range(4):
            donor = f"{prefix}{donor_idx}"
            n = 12
            groups = np.full(n, "Group1", dtype=object)
            if condition == "Disease":
                fraction = [0.25, 0.4, 0.6, 0.75][donor_idx]
                n_g2 = round(n * fraction)
                groups[-n_g2:] = "Group2"
            x = rng.normal(size=(n, 5))
            if condition == "Disease":
                x[groups == "Group2", 0] += 2.0
                x[groups == "Group2", 1] += 0.8
            rows.append(x)
            obs.extend(
                {
                    "SampleID": donor,
                    "Condition": condition,
                    "Group": groups[i],
                    "cell_type": "target",
                }
                for i in range(n)
            )
    matrix = np.vstack(rows)
    metadata = pd.DataFrame(obs, index=[f"cell{i}" for i in range(len(obs))])
    return ad.AnnData(
        X=matrix,
        obs=metadata,
        var=pd.DataFrame(index=[f"g{i}" for i in range(matrix.shape[1])]),
    )


def tiny_config():
    return IDCConfig.from_mapping(
        {
            "method": {"n_components": 2},
            "data": {
                "expression_source": "X",
                "upstream_transform": "identity",
                "control_label": "Healthy",
                "case_label": "Disease",
                "donor_key": "SampleID",
                "cell_type_key": "cell_type",
                "target_cell_type": "target",
            },
            "pu": {
                "membership_threshold": 0.0,
                "support": {
                    "minimum_cells_per_donor": 3,
                    "minimum_donors_per_class": 2,
                    "minimum_cells_per_class": 4,
                    "minimum_positives_per_case_donor": 1,
                },
            },
        }
    )


def quickstart_data(seed=17):
    """Synthetic counts made exactly as ``examples/quickstart_lowlevel.py::synthetic_data``."""
    from scipy import sparse

    rng = np.random.default_rng(seed)
    blocks, metadata = [], []
    for condition, prefix in [("Healthy", "H"), ("Disease", "D")]:
        for d in range(4):
            n = 120
            affected = np.zeros(n, dtype=bool)
            if condition == "Disease":
                affected[rng.choice(n, 60, replace=False)] = True
            mu = np.full((n, 30), 8.0)
            mu[affected, :8] *= 5.0
            mu *= rng.lognormal(0, 0.1, (1, 30))
            blocks.append(rng.poisson(mu))
            metadata.extend([{"donor": f"{prefix}{d}", "condition": condition} for _ in range(n)])
    obs = pd.DataFrame(metadata, index=[f"cell{i}" for i in range(len(metadata))])
    return ad.AnnData(
        sparse.csr_matrix(np.vstack(blocks)),
        obs=obs,
        var=pd.DataFrame(index=[f"gene{i}" for i in range(30)]),
    )


def quickstart_config():
    """Configuration of ``examples/quickstart_lowlevel.py::configuration``."""
    return IDCConfig.from_mapping(
        {
            "data": {
                "expression_source": "X",
                "upstream_transform": "identity",
                "control_label": "Healthy",
                "case_label": "Disease",
                "donor_key": "donor",
            }
        }
    )


def heldout_dl_inputs(n_sparse_genes=6, seed=5):
    """Held-out inputs for ``within_donor_dl.core`` built like ``examples/heldout_de.py``.

    Each disease donor is scored by IDC + PU fitted on the other donors, and its
    leave-gene-out scores come from ``LeaveGeneOutScores.from_compact_state``.
    ``n_sparse_genes`` near-zero count genes (outside the projection) are appended
    to the test genes so that the per-donor fit rules and NaN paths are exercised.
    Returns ``(C, donor, score, genes, lg)`` restricted to disease-donor cells.
    """
    from scipy import sparse
    from threadpoolctl import threadpool_limits

    from idc import (
        compact_state_from_fits,
        fit_idc,
        fit_pu,
        predict_compact_state,
        transform_cells,
    )
    from idc.within_donor_nb import LeaveGeneOutScores

    data, config = quickstart_data(), quickstart_config()
    disease = data[data.obs.condition == "Disease"].copy()
    rng = np.random.default_rng(seed)
    extra = rng.poisson(0.02, (disease.n_obs, n_sparse_genes))
    counts = sparse.hstack([disease.X, sparse.csr_matrix(extra)]).tocsr()
    genes = list(disease.var_names) + [f"sparse{i}" for i in range(n_sparse_genes)]
    donor = disease.obs.donor.to_numpy()
    score = np.empty(disease.n_obs)
    lg = {}
    with threadpool_limits(limits=1):
        for d in sorted(set(donor)):
            train = data[data.obs.donor != d].copy()
            held = disease[donor == d].copy()
            representation = fit_idc(train, sample_key="donor", condition_key="condition", config=config)
            embedding = transform_cells(representation, train, config=config)
            classifier = fit_pu(embedding, sample_key="donor", condition_key="condition", config=config)
            state = compact_state_from_fits(representation, classifier)
            prediction, _, _ = predict_compact_state(state, held, config=config)
            mask = donor == d
            score[mask] = prediction.disease_like_probability
            lg[d] = LeaveGeneOutScores.from_compact_state(state, counts[mask], genes, genes)
    return counts, donor, score, genes, lg


TL_GENES = [f"gene{i}" for i in range(28)] + ["MT-CO1", "RPL3", "rareH0"]


def tl_adata(seed=23, n_cells=(("A", 60), ("B", 40), ("C", 30))):
    """Quickstart-style counts extended for ``idc.tl.fit``.

    Donors H0-H3 (Healthy), D0-D3 (Disease) and P0-P1 (Pre, neither case nor control). Cell types: ``A`` in all
    donors (affected: genes 0-7), ``B`` in all donors (affected: genes 8-15), ``C`` in all Healthy donors but only
    D0-D1, so PU support (3 donors per class) fails and ``C`` is skipped. Half of the Disease cells and a quarter of
    the Pre cells are affected. ``MT-CO1`` and ``RPL3`` match the default ``exclude_genes``; ``rareH0`` is expressed
    only in donor H0, so it passes ``min_cpm`` only when H0 is a training donor. Counts are in ``layers["counts"]``.
    """
    from scipy import sparse

    rng = np.random.default_rng(seed)
    donors = [("H", "Healthy", 4), ("D", "Disease", 4), ("P", "Pre", 2)]
    affected_genes = {"A": slice(0, 8), "B": slice(8, 16), "C": slice(16, 24)}
    blocks, metadata = [], []
    for prefix, condition, count in donors:
        for d in range(count):
            donor = f"{prefix}{d}"
            for celltype, n in n_cells:
                if celltype == "C" and condition != "Healthy" and d >= 2:
                    continue
                affected = np.zeros(n, dtype=bool)
                share = {"Disease": 0.5, "Pre": 0.25}.get(condition, 0.0)
                if share:
                    affected[rng.choice(n, int(n * share), replace=False)] = True
                mu = np.full((n, len(TL_GENES)), 8.0)
                mu[affected, affected_genes[celltype]] *= 5.0
                mu *= rng.lognormal(0, 0.1, (1, len(TL_GENES)))
                mu[:, TL_GENES.index("rareH0")] = 0.5 if donor == "H0" else 0.0
                blocks.append(rng.poisson(mu))
                metadata.extend({"donor": donor, "condition": condition, "celltype": celltype} for _ in range(n))
    obs = pd.DataFrame(metadata, index=[f"cell{i}" for i in range(len(metadata))])
    counts = sparse.csr_matrix(np.vstack(blocks))
    data = ad.AnnData(counts.astype(np.float32), obs=obs, var=pd.DataFrame(index=TL_GENES))
    data.layers["counts"] = counts
    return data


# Two runs of the same computation can differ in the last bits (about 2e-16) when BLAS splits the work differently:
# another number of threads, another BLAS library, or fits running in parallel. Small eigenvector entries amplify this to
# about 1e-12 and the iterative negative binomial fits of the DE test to about 1e-10 (relative). A change in the
# computation itself moves values by far more than these tolerances.
FIT_RTOL, DE_RTOL, ATOL = 1e-10, 1e-8, 1e-12


def assert_close(actual, expected, rtol=FIT_RTOL):
    """Equal up to floating-point rounding; NaN positions must agree."""
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=rtol, atol=ATOL)


def assert_de_close(actual, expected):
    """Same DE table (or array) up to rounding; non-float columns and labels are compared exactly."""
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=DE_RTOL, atol=ATOL)
    else:
        assert_close(actual, expected, rtol=DE_RTOL)
