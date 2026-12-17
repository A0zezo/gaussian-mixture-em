import numpy as np
import pytest

from gmm import GaussianMixture


def blobs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal([-4, -4], 0.6, size=(n, 2))
    b = rng.normal([4, 4], 0.6, size=(n, 2))
    return np.vstack([a, b]), np.array([0] * n + [1] * n)


def test_recovers_two_well_separated_blobs():
    X, truth = blobs()
    model = GaussianMixture(n_components=2, seed=0).fit(X)
    predicted = model.predict(X)
    # the label numbering is arbitrary, so compare the partition
    agreement = max(np.mean(predicted == truth), np.mean(predicted != truth))
    assert agreement > 0.98
    assert np.allclose(sorted(model.means[:, 0]), [-4, 4], atol=0.5)


def test_log_likelihood_never_decreases():
    X, _ = blobs()
    model = GaussianMixture(n_components=2, max_iter=50, seed=1).fit(X)
    differences = np.diff(model.log_likelihoods)
    assert np.all(differences > -1e-6)


def test_bic_prefers_two_components_for_two_blobs():
    X, _ = blobs()
    scores = {}
    for k in (1, 2, 3):
        model = GaussianMixture(n_components=k, seed=2).fit(X)
        scores[k] = model.bic(X)
    assert scores[2] < scores[1]
    assert scores[2] < scores[3]


def test_responsibilities_are_a_distribution():
    X, _ = blobs(n=50)
    model = GaussianMixture(n_components=3, seed=3).fit(X)
    probabilities = model.predict_proba(X)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(probabilities >= 0.0)


def test_single_component_matches_the_sample_mean():
    X, _ = blobs(n=100)
    model = GaussianMixture(n_components=1, seed=4).fit(X)
    assert np.allclose(model.means[0], X.mean(axis=0), atol=0.1)


def test_seed_determinism():
    X, _ = blobs(n=100)
    a = GaussianMixture(n_components=2, seed=5).fit(X)
    b = GaussianMixture(n_components=2, seed=5).fit(X)
    assert np.allclose(a.means, b.means)


def test_validation():
    X, _ = blobs(n=10)
    with pytest.raises(ValueError):
        GaussianMixture(n_components=0)
    with pytest.raises(ValueError):
        GaussianMixture(max_iter=0)
    with pytest.raises(ValueError):
        GaussianMixture(tol=0)
    with pytest.raises(ValueError):
        GaussianMixture(n_components=5).fit(X[:3])
    with pytest.raises(ValueError):
        GaussianMixture().fit(np.zeros(5))
    with pytest.raises(RuntimeError):
        GaussianMixture().predict(X)
