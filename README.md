<div align="center">

<img src="assets/banner.svg" alt="Random Forest from scratch" width="100%"/>

![Python](https://img.shields.io/badge/Python-3.8%2B-15803d?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-0e3b4a?style=flat-square&logo=numpy&logoColor=white)
![Notebook](https://img.shields.io/badge/Jupyter-Colab-e11d48?style=flat-square&logo=jupyter&logoColor=white)

</div>

A **Decision Tree and Random Forest classifier written from scratch in NumPy** (no scikit-learn models), applied to the Kaggle Titanic survival dataset. Built for the ACM student chapter's ML recruitment task.

## What's inside

| Step | Details |
|---|---|
| **Exploration** | Survival rate by class (1st 63% · 2nd 47% · 3rd 24%), by sex (female 74% · male 19%), by age quintile and fare tercile |
| **Feature engineering** | Median/mode imputation, title extracted from `Name` (Mr, Mrs, Miss, Master…), `FamilySize`, age groups, fare quartiles, one-hot encoding |
| **Decision Tree** | Gini or entropy impurity, information gain, exhaustive best-split search, `max_depth` and `min_samples_split` stopping |
| **Random Forest** | Bootstrap sampling, √features random subspace per tree, majority vote |
| **Tuning** | Grid over trees ∈ {10, 50, 100, 200}, depth ∈ {3, 5, 10, None}, min split ∈ {2, 5, 10} |
| **Metrics** | Accuracy, confusion matrix, precision, recall and F1, also hand-written |

## Results (validation split)

| Metric | Value |
|---|---|
| Best grid-search accuracy | 83.2% |
| Refit best model: accuracy | 78.8% |
| Precision / Recall / F1 | 0.86 / 0.49 / 0.63 |

The model is precise when it predicts survival but misses about half of the survivors. The [summary report](Summary%20Report.pdf) covers the analysis and next steps.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Main.ipynb
```

The first cell uses Colab's `files.upload()` to load `train.csv`. Outside Colab, download `train.csv` from [Kaggle's Titanic competition](https://www.kaggle.com/competitions/titanic/data), place it next to the notebook, and replace that cell with `train = pd.read_csv("train.csv")`.

## Files

```
├── Main.ipynb          # full pipeline: EDA → features → tree/forest → tuning → metrics
├── Summary Report.pdf  # write-up of findings
└── requirements.txt
```
