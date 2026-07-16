# Adult Census Income — Binary Classification

Predicting whether a person's annual income exceeds $50K from demographic census
data — a university machine-learning course project (SWPS University).

> 📝 The notebook narrative is written in Polish; code, plots and results are
> self-explanatory.

## Dataset

**Adult Census Income** (UCI ML Repository), fetched at runtime from OpenML —
48,842 records, 12 features (age, education, occupation, marital status, weekly
hours, capital gains/losses, …). The target is imbalanced: ~76% `<=50K` vs ~24%
`>50K`, which is why model selection uses **F1-score** rather than raw accuracy.

## What's inside

- **EDA** — class balance, age/education/hours-per-week vs income
- **Preprocessing** as a single scikit-learn `Pipeline` + `ColumnTransformer`:
  median/mode imputation, `StandardScaler` for numeric features, `OneHotEncoder`
  for categoricals — fitted inside cross-validation folds, so there is no data leakage
- **Model comparison** — 7 classifiers tuned with `GridSearchCV` (3-fold CV, F1):
  Logistic Regression, Decision Tree, Random Forest, SVM, KNN, Gradient Boosting,
  MLP neural network
- **Evaluation** — classification report, confusion matrix, ROC/AUC curve,
  feature importances, learning curve with an overfitting diagnosis

## Results (test set, 9,769 samples)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest** | **0.865** | 0.800 | 0.583 | **0.674** |
| Gradient Boosting | 0.866 | 0.809 | 0.578 | 0.674 |
| MLP Neural Net | 0.850 | 0.717 | 0.615 | 0.662 |
| Decision Tree | 0.860 | 0.792 | 0.562 | 0.657 |
| Logistic Regression | 0.852 | 0.740 | 0.590 | 0.657 |
| KNN | 0.844 | 0.701 | 0.606 | 0.650 |
| SVM (RBF, capped iters) | 0.505 | 0.295 | 0.767 | 0.426 |

The learning-curve analysis shows the winning Random Forest still overfits
(near-perfect train score vs. lower validation score) — the notebook closes with a
reflection on class imbalance, dataset age and possible remedies.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook adult_income_classification.ipynb
```

The dataset downloads automatically via `fetch_openml` on first run.
