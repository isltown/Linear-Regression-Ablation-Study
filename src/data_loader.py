import numpy as np
from sklearn.datasets import make_regression

def generate_synthetic(n_samples=200, n_features=10, n_informative=None, noise=1.0, effective_rank=None, tail_strength=0.5, random_state=None):
    rng = np.random.RandomState(random_state)
    if n_informative is None:
        n_informative = min(n_features, max(1, n_features // 2))

    X, y, coef = make_regression(n_samples=n_samples,
                                    n_features=n_features,
                                    n_informative=n_informative,
                                    noise=noise,
                                    coef=True,
                                    random_state=rng)

    if effective_rank is not None and effective_rank < n_features:
        U = rng.normal(size=(n_features, effective_rank))
        Z = X.dot(U)
        X = Z.dot(U.T) + tail_strength * rng.normal(size=X.shape)
    return X, y, coef