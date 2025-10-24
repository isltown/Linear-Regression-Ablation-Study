import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('./Linear Regression Ablation Study/results/ablation_results.csv')
print("Number of runs:", len(df))
df.head()

#RMSE vs noise for different models
plt.figure(figsize=(6,4))
sns.lineplot(data=df, x='noise', y='rmse', hue='model_kind', marker='o')
plt.title('RMSE vs Noise')
plt.grid(True)
plt.show()

#RMSE vs number of features
plt.figure(figsize=(6,4))
sns.lineplot(data=df, x='n_features', y='rmse', hue='model_kind', marker='o')
plt.title('RMSE vs Number of Features')
plt.grid(True)
plt.show()

#R² vs effective rank (multicollinearity)
plt.figure(figsize=(6,4))
sns.lineplot(data=df, x='effective_rank', y='r2', hue='model_kind', marker='o')
plt.title('R² vs Multicollinearity (Effective Rank)')
plt.grid(True)
plt.show()
