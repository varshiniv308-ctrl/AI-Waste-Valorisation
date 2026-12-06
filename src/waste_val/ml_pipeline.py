
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import TransformedTargetRegressor


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = (
    ROOT
    / "data"
    / "datasets"
    / "05_bio4africa_hydrochar_characterisation"
    / "Machine learning database.xlsx"
)
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

CATEGORICAL_FEATURES = ["Feedstock type", "Raw biomass"]

NUMERIC_FEATURES = [
    "C_B", "H_B", "N_B", "O_B",
    "VM_B", "FC_B", "Ash_B",
    "BW", "T", "RT",
]

TARGET = "Yield_h"


def load_dataset(path=DATA_FILE):
    """Load linked database without modifying the source workbook."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_excel(path, sheet_name="Database_linked")

    # Convert whitespace-only cells to missing values in memory.
    df = df.replace(r"^\s*$", np.nan, regex=True)

    required = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET]

    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Required columns missing: {missing_columns}")

    for column in NUMERIC_FEATURES + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Do not impute: retain only complete cases for selected features.
    before = len(df)
    df = df.dropna(subset=required).copy()
    excluded = before - len(df)

    # Normalised group key prevents case/whitespace variants
    # of the same feedstock from appearing in both train and test.
    df["_group"] = (
        df["Raw biomass"]
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    if df["_group"].nunique() < 2:
        raise ValueError("Not enough distinct feedstock groups.")

    if len(df) < 20:
        raise ValueError("Too few complete records for model evaluation.")

    return df, {
        "original_rows": before,
        "usable_rows": len(df),
        "excluded_incomplete_rows": excluded,
        "feedstock_groups": int(df["_group"].nunique()),
    }


def build_preprocessor():
    categorical = Pipeline([
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])

    numeric = Pipeline([
        ("scale", StandardScaler()),
    ])

    return ColumnTransformer([
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("numeric", numeric, NUMERIC_FEATURES),
    ])


def build_models():
    return {
        "Dummy baseline": DummyRegressor(strategy="mean"),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }


def run_experiment():
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="sklearn",
    )

    df, audit = load_dataset()

    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET]
    groups = df["_group"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    if train_groups.intersection(test_groups):
        raise RuntimeError("Feedstock leakage detected in split.")

    results = []
    fitted_models = {}

    for name, estimator in build_models().items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        results.append({
            "model": name,
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "RMSE": float(
                np.sqrt(mean_squared_error(y_test, predictions))
            ),
            "R2": float(r2_score(y_test, predictions)),
        })

        fitted_models[name] = pipeline

    results_df = pd.DataFrame(results).sort_values(
        "MAE", ascending=True
    )

    # The baseline is for comparison, not a deployable predictive model.
    best_name = results_df.iloc[0]["model"]
    if best_name == "Dummy baseline":
        best_name = results_df.iloc[1]["model"]

    best_model = fitted_models[best_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_DIR / "hydrochar_yield_model.joblib")

    results_df.to_csv(
        REPORT_DIR / "ml_model_comparison.csv",
        index=False,
    )

    prediction_output = pd.DataFrame({
        "actual_yield_percent": y_test.to_numpy(),
        "predicted_yield_percent": best_model.predict(X_test),
        "feedstock": df.iloc[test_idx]["Raw biomass"].to_numpy(),
    })

    prediction_output.to_csv(
        REPORT_DIR / "ml_test_predictions.csv",
        index=False,
    )

    report = {
        "target": "Hydrochar yield (%)",
        "selected_model": best_name,
        "feature_columns": CATEGORICAL_FEATURES + NUMERIC_FEATURES,
        "excluded_post_conversion_columns": [
            "C_h", "H_h", "N_h", "O_h", "S_h",
            "VM_h", "FC_h", "Ash_h",
        ],
        "data_audit": audit,
        "training_rows": len(train_idx),
        "testing_rows": len(test_idx),
        "training_feedstock_groups": len(train_groups),
        "testing_feedstock_groups": len(test_groups),
        "group_overlap": len(train_groups.intersection(test_groups)),
        "model_results": results,
        "warning": (
            "Single group holdout evaluation. Results are preliminary "
            "and do not establish generalisation to all feedstocks."
        ),
    }

    with open(REPORT_DIR / "ml_evaluation_report.json", "w") as file:
        json.dump(report, file, indent=4)

    print("\nDATA AUDIT")
    print(json.dumps(audit, indent=2))

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    print("\nSELECTED MODEL:", best_name)
    print("Training rows:", len(train_idx))
    print("Testing rows:", len(test_idx))
    print("Feedstock group overlap:", len(train_groups & test_groups))
    print("\nSaved model:", MODEL_DIR / "hydrochar_yield_model.joblib")
    print("Saved reports:", REPORT_DIR)


if __name__ == "__main__":
    run_experiment()
