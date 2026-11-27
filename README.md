# Mushroom Edibility Classification

A Data Mining project by Myco Analytics. We will compare Logistic Regression and Decision Tree to predict mushroom edibility labels from physical traits, habitat, and season.

## Research Question

How well can these models predict edibility labels for simulated mushrooms from species held out during training?

## Dataset

We will use the [Secondary Mushroom dataset](https://archive.ics.uci.edu/dataset/848/secondary) from the UCI Machine Learning Repository. It contains 61,069 simulated records based on 173 mushroom species and is licensed under CC BY 4.0.

| Item | Details |
| --- | --- |
| Input features | 20 total: 3 numeric, 15 non-binary categorical, and 2 binary |
| Target column | `class` |
| Class `e` | 27,181 records labeled edible |
| Class `p` | 33,888 records labeled poisonous or of unknown edibility |

To obtain the data, open the UCI dataset page, download and extract `MushroomDataset.zip`, and locate `secondary_data.csv`.

## Methods and Evaluation

- **Baseline:** Predict the most frequent class in the training data.
- **Logistic Regression:** One-hot encode categorical features and scale numeric features.
- **Decision Tree:** One-hot encode categorical features and tune tree depth.

We will reserve about 20% of the species for the final test set and use the same five stratified group folds to compare both models and the baseline. Each species will stay within a single split or fold. Preprocessing will be fitted within each training fold.

We will report **macro F1** and **recall for class `p`** as mean ± standard deviation across the folds. The final test set will be used once, after model selection.

## Project Status

The project is at the proposal stage. We will add the notebooks, reproduction instructions, final report, and presentation as the work progresses. The evaluation will measure performance on simulated examples.

## Team

| Member | Planned responsibilities |
| --- | --- |
| Nilay Nida Perktaş | Data preparation, exploratory data analysis, and Decision Tree |
| Emirhan Uzun | Logistic Regression and model evaluation |

## References

[1] D. Wagner, D. Heider, and G. Hattab, “Secondary Mushroom,” UCI Machine Learning Repository, 2021. https://doi.org/10.24432/C5FP5Q

[2] D. Wagner, D. Heider, and G. Hattab, “Mushroom data creation, curation, and simulation to support classification tasks,” Scientific Reports, vol. 11, Art. no. 8134, 2021. https://doi.org/10.1038/s41598-021-87602-3
