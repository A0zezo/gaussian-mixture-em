# gaussian-mixture-em

Gaussian mixture models fitted by expectation maximisation, with full covariance components, a
monotone log-likelihood and BIC for choosing the number of components. The demo asks whether EM finds
the planted clusters or a local optimum.

## Layout

```
gmm/em.py          GaussianMixture: fit, predict, predict_proba, score, bic
tests/test_em.py   7 tests: blob recovery, monotone likelihood, BIC, determinism, validation
demo.py           the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
400 points, two blobs at (-4,-4) and (4,4)

 components   log-likelihood         BIC  iterations  mean log-lik per point
          1          -1687.5      3405.0           3                  -4.219
          2          -1125.7      2317.2          82                  -2.814
          3          -1120.2      2342.2         167                  -2.800
          4          -1114.3      2366.4         200                  -2.786

does EM find the two blobs, or just a local optimum? (10 seeds, 2 components)
  cluster agreement: min 1.000, mean 1.000, max 1.000
  runs that reached at least 0.98 agreement: 10 of 10

when the blobs overlap, the answer stops being obvious
  separation  4.0: 2-component BIC     2317.2, 1-component BIC     3405.0
  separation  2.0: 2-component BIC     2317.2, 1-component BIC     2869.6
  separation  1.0: 2-component BIC     2265.6, 1-component BIC     2381.2

log-likelihood per iteration, first five and last
  -2151.4, -1630.9, -1468.7, -1392.3, -1265.0 ... -1125.7, -1125.7, -1125.7
  monotone: True
```

`python -m pytest -q`:

```
7 passed in 0.23s
```

## What the numbers say

- BIC picks two components for two blobs: 2317.2 against 3405.0 for one component, 2342.2 for three
  and 2366.4 for four.
- EM found the planted partition in all 10 seeds, with cluster agreement of 1.000 every time. That is
  the easy case: well-separated blobs are where EM is reliable.
- Log-likelihood rises monotonically from -2151.4 to -1125.7 and stops when the change drops below
  1e-6, after 82 iterations for two components and 200 (the cap) for four.
- With overlapping blobs the 1-component BIC falls from 3405.0 to 2381.2 as separation shrinks, while
  the 2-component BIC barely moves, which is the comparison BIC is designed for.

## Limits

- Full covariance only: no tied, diagonal or spherical variants, and no regularisation beyond a fixed
  1e-6 ridge.
- Initialisation picks random points from the data, so a bad seed can land in a local optimum. The
  demo shows it did not here, not that it never will.
- No missing data, no sample weights, no variational inference.
- k-means initialisation and multiple restarts, which real libraries use, are left to the caller.
