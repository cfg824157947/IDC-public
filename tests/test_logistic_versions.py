"""The PU logistic regression gives the same coefficients with every supported scikit-learn version."""
import numpy as np
import pytest
import sklearn

from helpers import quickstart_config
from idc import pu


def _data(seed, n=600):
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.3).astype(int)
    features = rng.normal(size=(n, 2))
    features[:, 0] += (0.5 + seed) * labels
    weights = rng.lognormal(0, 0.7, n)
    for value in (0, 1):
        weights[labels == value] *= n / 2 / weights[labels == value].sum()
    return features, labels, weights


# Coefficients, intercept and number of optimizer iterations from scikit-learn 1.7.2 (before the tolerance was adapted
# to older versions). scikit-learn < 1.4 with an unscaled tolerance differs by up to about 1e-3 (relative).
EXPECTED = {
    0: ([0.30079516868996936, -0.23213711176795013, -0.08611847071868439], 3),
    1: ([1.5784750843197497, -0.024884281575314568, -1.1765894559955992], 8),
    2: ([2.671582348023508, 0.06004724816299007, -3.4285885171076607], 11),
    3: ([3.3927249760276372, -0.09923031160174672, -6.12990910051332], 12),
}


@pytest.mark.parametrize("seed", sorted(EXPECTED))
def test_logistic_fit_is_independent_of_scikit_learn_version(seed):
    coefficients, iterations = EXPECTED[seed]
    fit = pu._fit_logistic(*_data(seed), quickstart_config())
    np.testing.assert_allclose([*fit.coefficient, fit.intercept], coefficients, rtol=1e-10)
    assert fit.optimizer_iterations == iterations


@pytest.mark.parametrize("version, scaled", [("1.2.0", True), ("1.3.2", True), ("1.4.0", False), ("1.10.0", False),
                                             ("1.11.dev0", False), ("2.0.0", False)])
def test_tolerance_is_scaled_only_before_1_4(monkeypatch, version, scaled):
    monkeypatch.setattr(sklearn, "__version__", version)
    assert pu._logistic_tolerance(1e-4, np.full(50, 2.0)) == (1e-4 * 100.0 if scaled else 1e-4)
