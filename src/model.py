import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
class LRModel:
    def __init__(self, kind='ols', alpha=1.0, random_state=None):
        kind = kind.lower()
        self.kind = kind
        self.alpha = alpha
        self.random_state = random_state
        if kind == 'ols':
            self.model = LinearRegression()
        elif kind == 'ridge':
            self.model = Ridge(alpha=alpha, random_state=random_state)
        elif kind == 'lasso':
            self.model = Lasso(alpha=alpha, random_state=random_state, max_iter=50000)
        else:
            raise ValueError('Unknown kind: ' + kind)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def coef_(self):
        return getattr(self.model, 'coef_', None)