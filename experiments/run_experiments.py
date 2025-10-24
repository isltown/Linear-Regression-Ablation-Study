import argparse
import os
from pathlib import Path
import itertools
from src.ablation import run_grid_experiments


def make_grid():

    grid = []
    n_features_list = [5, 10, 50]
    noise_list = [0.1, 1.0, 5.0]
    n_samples_list = [100, 500]
    effective_rank_list = [None, 2, 5]
    model_kinds = [('ols', None), ('ridge', 1.0), ('lasso', 0.1)]

    for n_features, noise, n_samples, eff_rank, (kind, alpha) in itertools.product(
        n_features_list, noise_list, n_samples_list, effective_rank_list, model_kinds):
        cfg = {
            'n_features': n_features,
            'noise': noise,
            'n_samples': n_samples,
            'effective_rank': eff_rank,
            'model_kind': kind,
        }
        if alpha is not None:
            cfg['alpha'] = alpha
        grid.append(cfg)
    return grid


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', type=str, default='results')
    parser.add_argument('--n-repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_csv = outdir / 'ablation_results.csv'

    grid = make_grid()
    print(f'Running {len(grid)} configurations x {args.n_repeats} repeats = {len(grid) * args.n_repeats} runs')
    df = run_grid_experiments(grid, out_csv=str(out_csv), n_repeats=args.n_repeats, seed=args.seed)
    print('Saved results to', out_csv)

if __name__ == '__main__':
    main()