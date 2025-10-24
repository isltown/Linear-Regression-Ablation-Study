import os
import time
import numpy as np
import pandas as pd
from .data_loader import generate_synthetic
from .model import LRModel
from .utils import evaluate_regression
from sklearn.preprocessing import StandardScaler

def run_single_experiment(cfg):

    X, y, coef = generate_synthetic(n_samples=cfg.get('n_samples', 200),
                                    n_features=cfg.get('n_features', 10),
                                    n_informative=cfg.get('n_informative', None),
                                    noise=cfg.get('noise', 1.0),
                                    effective_rank=cfg.get('effective_rank', None),
                                    tail_strength=cfg.get('tail_strength', 0.5),
                                    random_state=cfg.get('seed', None))
    
    n = X.shape[0]
    idx = np.arange(n)
    rng = np.random.RandomState(cfg.get('seed', None))
    rng.shuffle(idx)
    cut = int(0.8 * n)
    train_idx = idx[:cut]
    test_idx = idx[cut:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LRModel(kind=cfg.get('model_kind', 'ols'), alpha=cfg.get('alpha', 1.0), random_state=cfg.get('seed', None))
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_regression(y_test, y_pred)
    out = {**cfg}
    out.update(metrics)
    coef_est = model.coef_()
    if coef_est is not None:
        out['coef_l2'] = float(np.linalg.norm(coef_est))
        out['coef_nzero'] = int((np.abs(coef_est) > 1e-8).sum())
    return out

def run_grid_experiments(grid, out_csv, n_repeats=3, seed=0):
    results = []
    seeds = list(range(seed, seed + n_repeats))
    for cfg in grid:
        for s in seeds:
            cfg_run = dict(cfg)
            cfg_run['seed'] = s
            res = run_single_experiment(cfg_run)
            res['time'] = time.time()
            results.append(res)
    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False)
    return df