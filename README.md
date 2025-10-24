# Linear Regression Ablation Study

This repository contains code to run systematic ablation studies on linear regression models (OLS, Ridge, Lasso). The goal is to measure how changes in dataset characteristics and model choices affect performance.

### Ablations included

- Noise level (Gaussian noise)
- Number of features (dimensionality)
- Sample size
- Multicollinearity (feature correlation)
- Regularization type and strength (OLS, Ridge, Lasso)

# Methodology 

## Step - 1 Synthetic Dataset Generation
A fully configurable synthetic data generator (`src/data_loader.py`) was built using `sklearn.datasets.make_regression`.  
It allows dynamic control of:
- Number of samples and features  
- Amount of Gaussian noise  
- Level of multicollinearity using `effective_rank`  
- Sparsity of true coefficients  

This makes the data **experimentally controllable** for isolating each factor during ablation.

---

## Step - 2 Model Implementation
Three regression models were implemented and wrapped in a unified interface (`src/model.py`):
- **OLS (Ordinary Least Squares)** — no regularization  
- **Ridge Regression** — L2 regularization to stabilize weights  
- **Lasso Regression** — L1 regularization to enforce sparsity  

Each model exposes `.fit()` and `.predict()` methods to ensure consistent evaluation.

---

## Step - 3 Experimental Framework
An automated experiment runner (`experiments/run_experiments.py`) systematically sweeps across:
- Feature counts: `[5, 10, 50]`
- Noise levels: `[0.1, 1.0, 5.0]`
- Sample sizes: `[100, 500]`
- Effective rank: `[None, 2, 5]`
- Models: `[OLS, Ridge, Lasso]`

The script executes all configurations in a reproducible grid, repeating each setting multiple times with different random seeds.  
Each run records:
- RMSE  
- MSE  
- R² score  
- L2 norm and sparsity of learned coefficients  

All results are logged in `results/ablation_results.csv`.

---

## Step - 4 Evaluation and Visualization
Evaluation metrics and visualization utilities are defined in `src/evaluate.py` and `scripts/plot_results.py`.  
Generated plots include:
1. **RMSE vs Noise**
2. **RMSE vs Number of Features**
3. **R² vs Multicollinearity (Effective Rank)**  

Plots are automatically saved in `results/plots/` and summarize the performance trends across all models.

---

## Step 5 - Analysis and Insights
Post-analysis (done via script or notebook) reveals:
- Ridge regression consistently yields the **most stable and robust performance** across all variations.
- OLS suffers significantly under **multicollinearity and high dimensionality**.
- Lasso offers a good balance when true feature sparsity exists but can underfit otherwise.
- Increasing noise degrades all models but Ridge is least affected due to regularization.

---

# Results and Discussion

## 1. RMSE vs Number of Features
As dimensionality increases, all models experience higher error.  
Ridge regression shows smoother error growth, while Lasso performs similarly but sometimes underfits at low feature counts.

<img width="597" height="460" alt="Screenshot 2025-10-24 at 10 49 40 AM" src="https://github.com/user-attachments/assets/0301497f-8da6-4e27-9cd7-b1f2923585d1" />

**Observation:**  
> Ridge controls variance effectively when features outnumber samples.

---

## 2. R² vs Multicollinearity (Effective Rank)
When feature correlation decreases (higher effective rank), performance improves.  
Ridge maintains higher R² values than both OLS and Lasso across all levels of collinearity.

<img width="592" height="457" alt="Screenshot 2025-10-24 at 10 49 51 AM" src="https://github.com/user-attachments/assets/e6f63870-296f-41b8-8e83-0053954c6931" />

**Observation:**  
> Ridge is the most robust model under correlated input conditions.

---

## 3. RMSE vs Noise
Noise increases lead to gradual performance degradation, but Ridge again shows the lowest RMSE, indicating better generalization.

<img width="596" height="460" alt="Screenshot 2025-10-24 at 10 49 28 AM" src="https://github.com/user-attachments/assets/accf1551-87b8-482f-a803-b6fba4d14ecc" />

**Observation:**  
> Ridge regression offers the most stable solution under noisy data.

---

**Conclusion:**  
> Ridge regression consistently provides the best trade-off between bias, variance, and stability across varied data conditions.  
> The ablation study empirically confirms the theoretical benefits of L2 regularization.

---
