import os
import pandas as pd
import matplotlib.pyplot as plt
from .utils import evaluate_regression

def save_metrics(metrics_list, out_csv):
    df = pd.DataFrame(metrics_list)
    df.to_csv(out_csv, index=False)
    return df

def plot_ablation(df, x_col, metric='rmse', hue=None, out_png=None):
    plt.figure(figsize=(6,4))
    if hue is None:
        plt.plot(df[x_col], df[metric], marker='o')
    else:
        for k, g in df.groupby(hue):
            plt.plot(g[x_col], g[metric], marker='o', label=str(k))
        plt.legend()
    plt.xlabel(x_col)
    plt.ylabel(metric)
    plt.title(f'{metric} vs {x_col}')
    plt.grid(True)
    if out_png:
        os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
        plt.savefig(out_png, bbox_inches='tight')
    plt.close()