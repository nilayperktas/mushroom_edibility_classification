# Mushroom Edibility Classification | Myco Analytics

An academic Data Mining team project investigating whether machine learning models can classify simulated mushroom edibility labels for species that were not included in training. The focus is a leakage-aware evaluation rather than maximizing accuracy on randomly mixed records.

**Status:** Training, cross-validation, and held-out evaluation are available in the repository.  
**Stack:** Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter Notebook

## Dataset

[UCI Secondary Mushroom dataset](https://archive.ics.uci.edu/dataset/848/secondary) — 61,069 simulated records based on 173 species, with 20 predictive features (3 numeric and 17 categorical, including 2 binary features).

| Split | Records | Species |
|---|---:|---:|
| Training and validation | 48,714 | 138 |
| Held-out test | 12,355 | 35 |
| **Total** | **61,069** | **173** |

Target: `class` — `e` (edible) or `p` (poisonous or unknown edibility). The species group ID is used for splitting, not as a predictor.

## Methodology

1. Explored training data, label balance, feature types, and missing-value distributions.
2. Created five stratified species-grouped folds; checked that no species appeared on both sides of a fold or in both the training and test splits.
3. Used median imputation and StandardScaler for numeric features, and explicit missing-category handling with one-hot encoding for categorical features.
4. Fitted preprocessing separately within each fold to avoid validation leakage.
5. Compared a majority-class baseline, Logistic Regression, thresholded Linear Regression, and a Decision Tree (maximum depth 5).
6. Selected the model by mean validation macro-F1, then refitted on all training data and evaluated it on the held-out species.

Linear Regression treats `e = 0` and `p = 1` as numeric targets and maps scores of at least 0.50 to class `p`. Its scores are not probabilities.

## Results

### Five-fold validation

| Method | Mean macro-F1 | Macro-F1 SD | Mean recall for class p |
|---|---:|---:|---:|
| Linear Regression | **0.5446** | 0.0582 | 0.6146 |
| Logistic Regression | 0.5357 | 0.0562 | 0.5965 |
| Decision Tree | 0.4776 | 0.0812 | 0.5116 |
| Majority-class baseline | 0.3581 | 0.0061 | 1.0000 |

All three fitted models exceeded the majority-class baseline in mean macro-F1. Linear Regression was selected for the final evaluation; the closely spaced validation means do not establish a statistically significant difference between the top two models.

### Held-out test

| Selected model | Macro-F1 | Recall for class p |
|---|---:|---:|
| Thresholded Linear Regression | **0.5604** | **0.7373** |

The model correctly predicted 4,945 of 6,707 held-out records labeled `p`. These results highlight the challenge of generalizing to unseen species, even with simulated data.

**Limitations:** This research is based on simulated records. It is not a real-world mushroom identification or food-safety tool and must never be used to decide whether a mushroom is safe to eat.

## Repository and reproduction

| File | Purpose |
|---|---|
| [01_train_preprocessing.ipynb](01_train_preprocessing.ipynb) | Training EDA, preprocessing, group-aware cross-validation and model comparison |
| [02_final_test_evaluation.ipynb](02_final_test_evaluation.ipynb) | Refit and recorded held-out evaluation |
| `secondary_data_generated.csv` | Dataset |
| `train.csv`, `test.csv` | Prepared species-disjoint splits |

```bash
git clone https://github.com/nilayperktas/mushroom_edibility_classification.git
cd mushroom_edibility_classification
python -m pip install numpy pandas scikit-learn matplotlib jupyter ipykernel
jupyter notebook
```

Open the training notebook first, then the final-test notebook to review the recorded evaluation. The CSVs use semicolon delimiters. Avoid using held-out results to tune models.

## Team

Myco Analytics — Nilay Nida Perktaş and Emirhan Uzun. The project proposal assigned Nilay data preparation, EDA, and Decision Tree work, and Emirhan Logistic Regression and evaluation work.

## Dataset attribution and references

- Wagner, D., Heider, D., and Hattab, G. (2021). *Secondary Mushroom*. UCI Machine Learning Repository. [DOI: 10.24432/C5FP5Q](https://doi.org/10.24432/C5FP5Q). Dataset licensed under CC BY 4.0.
- Wagner, D., Heider, D., and Hattab, G. (2021). Mushroom data creation, curation, and simulation to support classification tasks. *Scientific Reports*, 11, 8134. [DOI: 10.1038/s41598-021-87602-3](https://doi.org/10.1038/s41598-021-87602-3).
