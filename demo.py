"""Fitting mixtures: likelihood, BIC and how often EM lands on the right answer."""
import numpy as np

from gmm import GaussianMixture


def blobs(n=200, seed=0, separation=4.0):
    rng = np.random.default_rng(seed)
    a = rng.normal([-separation, -separation], 0.7, size=(n, 2))
    b = rng.normal([separation, separation], 0.7, size=(n, 2))
    return np.vstack([a, b]), np.array([0] * n + [1] * n)


X, truth = blobs()
print(f"{len(X)} points, two blobs at (-4,-4) and (4,4)")
print()
print(f"{'components':>11}{'log-likelihood':>17}{'BIC':>12}{'iterations':>12}{'mean log-lik per point':>24}")
for k in (1, 2, 3, 4):
    model = GaussianMixture(n_components=k, seed=0).fit(X)
    print(f"{k:>11}{model.log_likelihoods[-1]:>17.1f}{model.bic(X):>12.1f}"
          f"{model.n_iter:>12}{model.score(X):>24.3f}")

print()
print("does EM find the two blobs, or just a local optimum? (10 seeds, 2 components)")
agreements = []
for seed in range(10):
    model = GaussianMixture(n_components=2, seed=seed).fit(X)
    predicted = model.predict(X)
    agreements.append(max(np.mean(predicted == truth), np.mean(predicted != truth)))
print(f"  cluster agreement: min {min(agreements):.3f}, mean {np.mean(agreements):.3f}, "
      f"max {max(agreements):.3f}")
print(f"  runs that reached at least 0.98 agreement: {sum(a >= 0.98 for a in agreements)} of 10")

print()
print("when the blobs overlap, the answer stops being obvious")
for separation in (4.0, 2.0, 1.0):
    X_overlap, _ = blobs(n=200, separation=separation)
    model = GaussianMixture(n_components=2, seed=0).fit(X_overlap)
    one = GaussianMixture(n_components=1, seed=0).fit(X_overlap)
    print(f"  separation {separation:>4}: 2-component BIC {model.bic(X_overlap):>10.1f}, "
          f"1-component BIC {one.bic(X_overlap):>10.1f}")

print()
print("log-likelihood per iteration, first five and last")
model = GaussianMixture(n_components=2, seed=3).fit(X)
print("  " + ", ".join(f"{value:.1f}" for value in model.log_likelihoods[:5]) + " ... "
      + ", ".join(f"{value:.1f}" for value in model.log_likelihoods[-3:]))
print(f"  monotone: {all(b >= a - 1e-9 for a, b in zip(model.log_likelihoods, model.log_likelihoods[1:]))}")
