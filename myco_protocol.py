"""Shared species-grouped classification protocol for both team members."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
SEED = 42
TARGET = "class"
GROUP = "species_group_id"
NUMERIC = ["cap-diameter", "stem-height", "stem-width"]
RESULT_PATH = ROOT / "final_assessment_scores.json"
PRIMARY = "Macro F1"
METRICS = (PRIMARY, "Balanced accuracy", "p recall", "e recall")


def score_predictions(y, predicted):
    return {
        PRIMARY: f1_score(y, predicted, labels=["e", "p"], average="macro", zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y, predicted),
        "p recall": recall_score(y, predicted, pos_label="p", zero_division=0),
        "e recall": recall_score(y, predicted, pos_label="e", zero_division=0),
    }


def score_estimator(estimator, X, y):
    return score_predictions(y, estimator.predict(X))


def load_split(filename):
    data = pd.read_csv(
        ROOT / filename, sep=";", keep_default_na=False, na_values=["", "?"],
        low_memory=False,
    )
    if set(data[TARGET]) != {"e", "p"} or data[GROUP].isna().any():
        raise ValueError(f"Invalid labels or groups in {filename}")
    if not data.groupby(GROUP)[TARGET].nunique().eq(1).all():
        raise ValueError(f"A species has inconsistent labels in {filename}")
    if not data[GROUP].value_counts().eq(353).all():
        raise ValueError(f"A species group is incomplete in {filename}")
    return data.drop(columns=[TARGET, GROUP]), data[TARGET], data[GROUP]


def shared_folds(X, y, groups):
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
    for fit_rows, validation_rows in folds:
        if not set(groups.iloc[fit_rows]).isdisjoint(groups.iloc[validation_rows]):
            raise ValueError("A species appears on both sides of a fold")
        if set(y.iloc[fit_rows]) != {"e", "p"} or set(y.iloc[validation_rows]) != {"e", "p"}:
            raise ValueError("Each fold side must contain both classes")
    return folds


def preprocessor(columns):
    categorical = [column for column in columns if column not in NUMERIC]
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])


def model_specs():
    balanced = {"class_weight": "balanced", "random_state": SEED}
    return {
        "Majority-class baseline": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic Regression": (LogisticRegression(max_iter=1000, **balanced), {"model__C": [0.1, 1.0]}),
        "Decision Tree": (DecisionTreeClassifier(**balanced), {"model__max_depth": [4, 8]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=40, n_jobs=1, **balanced),
            {"model__max_depth": [6, 12]},
        ),
        "Extra Trees": (
            ExtraTreesClassifier(n_estimators=40, n_jobs=1, **balanced),
            {"model__max_depth": [6, 12]},
        ),
    }


def feature_selector(path):
    if path == "ANOVA filter":
        return SelectKBest(score_func=f_classif, k=32)
    raise ValueError(f"Unknown selection path: {path}")


def run_path(path, X, y, folds, *, selector_factory=None):
    """Tune each model and feature set on the shared training folds."""
    rows, fitted, feature_sets = [], {}, {}
    for name, (model, grid) in model_specs().items():
        subsets = {"Full": "passthrough"}
        if not isinstance(model, DummyClassifier):
            subsets[path] = feature_selector(path) if selector_factory is None else selector_factory()
        for subset, selector in subsets.items():
            pipeline = Pipeline([
                ("preprocess", preprocessor(X.columns)),
                ("select", selector),
                ("model", model),
            ])
            search = GridSearchCV(
                pipeline, grid, cv=folds, scoring=score_estimator, refit=PRIMARY,
                return_train_score=True, error_score="raise",
            )
            start = perf_counter()
            search.fit(X, y)
            elapsed = perf_counter() - start

            key = (name, subset)
            fitted[key] = search.best_estimator_
            estimator = fitted[key]
            names = estimator.named_steps["preprocess"].get_feature_names_out()
            if subset != "Full":
                names = names[estimator.named_steps["select"].get_support()]
            feature_sets[key] = names.tolist()

            result = search.cv_results_
            best_index = search.best_index_
            row = {
                "Model": name, "Feature set": subset, "Features": len(names),
                "Search and refit (s)": elapsed, "Settings": search.best_params_,
                "Train Macro F1 mean": result[f"mean_train_{PRIMARY}"][best_index],
            }
            for metric in METRICS:
                row[f"{metric} mean"] = result[f"mean_test_{metric}"][best_index]
                row[f"{metric} SD"] = result[f"std_test_{metric}"][best_index]
            rows.append(row)

    results = pd.DataFrame(rows).set_index(["Model", "Feature set"])
    results["Macro F1 gap"] = results["Train Macro F1 mean"] - results["Macro F1 mean"]
    return results.sort_values("Macro F1 mean", ascending=False, kind="stable"), fitted, feature_sets


def validation_errors(estimator, X, y, folds):
    predictions = cross_val_predict(clone(estimator), X, y, cv=folds)
    return pd.crosstab(y, predictions, rownames=["Actual"], colnames=["Predicted"]).reindex(
        index=["e", "p"], columns=["e", "p"], fill_value=0,
    )


def model_importance(estimator, names):
    model = estimator.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        weights = model.feature_importances_
        label = "Impurity importance"
    else:
        weights = np.abs(model.coef_[0])
        label = "Absolute coefficient"
    return pd.Series(weights, index=names, name=label).nlargest(12).to_frame()


def individual_winner(results, path):
    """Choose the leading individual subset while keeping Full as a shared reference."""
    return results.xs(path, level="Feature set").index[0], path


def comparison_table(results, path):
    columns = ["Features", "Settings", "Search and refit (s)", "Macro F1 gap"]
    table = results[columns].copy()
    for metric in METRICS:
        table[f"{metric} CV"] = [
            f"{mean:.4f} ± {sd:.4f}"
            for mean, sd in zip(results[f"{metric} mean"], results[f"{metric} SD"])
        ]
        table[f"{metric} test"] = None

    if RESULT_PATH.is_file():
        saved = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        for subset, expected in (("Full", full_winner(results)), (path, individual_winner(results, path))):
            if subset not in saved["models"]:
                continue
            winner = saved["models"][subset]
            key = (winner["model"], subset)
            if key != expected or winner["settings"] != results.loc[key, "Settings"]:
                raise ValueError("Saved final result does not match the current training selection")
            scores = winner["metrics"].copy()
            errors = winner["errors"]
            correct_e = errors["actual_e_predicted_e"]
            scores["e recall"] = correct_e / (correct_e + errors["actual_e_predicted_p"])
            for metric in METRICS:
                table.loc[key, f"{metric} test"] = f"{scores[metric]:.4f}"

    def mark_leaders(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        for metric in METRICS:
            means = results[f"{metric} mean"]
            styles.loc[means.eq(means.max()), f"{metric} CV"] = "font-weight: bold"
            test_scores = pd.to_numeric(data[f"{metric} test"])
            styles.loc[test_scores.eq(test_scores.max()), f"{metric} test"] = "font-weight: bold"
        return styles

    return table.style.format(
        {"Search and refit (s)": "{:.2f}", "Macro F1 gap": "{:.4f}"},
        na_rep="—",
    ).apply(mark_leaders, axis=None)


def full_winner(results):
    return results.xs("Full", level="Feature set").index[0], "Full"
