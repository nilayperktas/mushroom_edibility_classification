# Myco Analytics | Mushroom edibility classification

FEE308 Data Mining · Nilay Nida Perktaş and Emirhan Uzun

How well can physical traits, habitat and season predict edibility labels for species groups absent from training? We compare full-feature models with ANOVA and recursive feature elimination (RFE). These simulated data cannot establish whether a mushroom is safe to eat.

## Setup

Open the repository root in VS Code with the Python and Jupyter extensions. Use Python 3.12 to reproduce the comparison environment. Create a virtual environment once.

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Run `python -m pip install -r requirements.txt` and select the same environment as the notebook kernel.

## Run order

Run each notebook from top to bottom in the repository root. Keep the included CSV and JSON files there.

1. [Data exploration](01_EDA_Preprocessing.ipynb) documents the split and training data.
2. [Nilay’s ANOVA analysis](02_Nilay_ANOVA.ipynb) selects 32 encoded columns and compares models.
3. [Emirhan’s RFE analysis](03_Emirhan_RFE.ipynb) selects 24 encoded columns and exports nine rows to `emirhan_rfe_results.csv`.
4. [Team comparison](EmirhanUzun_23040102072_MycoAnalytics_FEE308_4.ipynb) reruns training-only ANOVA validation, checks the shared reference and produces [all validation results](team_cv.csv) and [finalists](team_finalists.csv). This notebook can also run independently from the included RFE export.

## Data and evaluation

D. Wagner, D. Heider and G. Hattab, [Secondary Mushroom](https://archive.ics.uci.edu/dataset/848/secondary), UCI Machine Learning Repository, 2021. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The source file is `secondary_data_generated.csv`. We added a group identifier for each block of 353 simulated rows as a proxy for species. The semicolon-delimited training and test files contain 48,714 rows in 138 groups and 12,355 rows in 35 separate groups. We exclude the identifier and target from predictors. The labels are edible (e) and poisonous or unknown (p).

Both paths use `myco_protocol.py`, seed 42 and five stratified group folds. Preprocessing and selection are fitted inside each training fold. We rank by mean Macro F1 and report balanced accuracy and both class recalls. We compare a majority baseline, Logistic Regression, Decision Tree, Random Forest and Extra Trees. Reusing tuning folds for comparison can introduce optimism.

| Model | Validation Macro F1 (mean ± SD) | Test Macro F1 |
| --- | --- | --- |
| Random Forest, full | 0.6120 ± 0.0449 | 0.6741 |
| Extra Trees, ANOVA | 0.6040 ± 0.0606 | 0.5655 |
| Extra Trees, RFE | 0.5301 ± 0.0794 | 0.5565 |

The test split had already been used in earlier experiments. The full and ANOVA scores come from `final_assessment_scores.json`. Its RFE entry refers to Logistic Regression. The supplementary Extra Trees result comes from `rfe_holdout.json`. Keep this file in place. If it is missing, `evaluate_rfe.py` fits the frozen pipeline and runs test predictions again. No separate evaluation command is needed.
