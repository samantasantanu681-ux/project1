"""Train and use a student final-score prediction model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FEATURES = [
    "study_hours_week",
    "attendance_rate",
    "previous_score",
    "assignment_completion",
    "sleep_hours",
]
TARGET = "final_score"


def generate_demo_data(
    n_samples: int = 1200, random_state: int = 42
) -> pd.DataFrame:
    """Create reproducible synthetic data for trying the project without a CSV."""
    rng = np.random.default_rng(random_state)
    study_hours = rng.uniform(0, 40, n_samples)
    attendance = rng.uniform(50, 100, n_samples)
    previous_score = rng.uniform(30, 100, n_samples)
    assignments = rng.uniform(35, 100, n_samples)
    sleep = rng.uniform(4, 10, n_samples)

    sleep_effect = np.maximum(0, 1 - np.abs(sleep - 8) / 5)
    final_score = (
        0.30 * previous_score
        + 0.22 * attendance
        + 0.18 * np.minimum(study_hours * 2.5, 100)
        + 0.20 * assignments
        + 0.10 * sleep_effect * 100
        + rng.normal(0, 5, n_samples)
    )

    return pd.DataFrame(
        {
            "study_hours_week": study_hours.round(1),
            "attendance_rate": attendance.round(1),
            "previous_score": previous_score.round(1),
            "assignment_completion": assignments.round(1),
            "sleep_hours": sleep.round(1),
            TARGET: np.clip(final_score, 0, 100).round(1),
        }
    )


def validate_data(data: pd.DataFrame) -> None:
    """Check that the training data has the expected numeric columns."""
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    if len(data) < 10:
        raise ValueError("Provide at least 10 rows of training data.")
    if data[required].select_dtypes(exclude="number").columns.tolist():
        raise ValueError("All feature and final_score columns must be numeric.")
    if data[TARGET].isna().any():
        raise ValueError("final_score cannot contain missing values.")
    if not data[TARGET].between(0, 100).all():
        raise ValueError("final_score values must be between 0 and 100.")


def _new_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=250,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_model(data: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Evaluate the model on a holdout split, then fit it on all provided rows."""
    validate_data(data)
    features = data[FEATURES]
    target = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    evaluation_model = _new_pipeline()
    evaluation_model.fit(x_train, y_train)
    predictions = evaluation_model.predict(x_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }

    model = _new_pipeline()
    model.fit(features, target)
    return model, metrics


def save_model(model: Pipeline, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, destination)


def load_model(path: str | Path) -> dict[str, Any]:
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("The selected file is not a student performance model.")
    if artifact.get("features") != FEATURES:
        raise ValueError("The model's feature schema does not match this project.")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train and save a model")
    train_parser.add_argument(
        "--data",
        help="CSV with the required columns (uses synthetic demo data if omitted)",
    )
    train_parser.add_argument(
        "--model", default="models/student_performance.joblib", help="Output model path"
    )

    predict_parser = commands.add_parser("predict", help="Predict a student's score")
    predict_parser.add_argument("--model", required=True, help="Saved model path")
    predict_parser.add_argument(
        "--json", action="store_true", help="Print the prediction as JSON"
    )
    predict_parser.add_argument("--study-hours-week", type=float, required=True)
    predict_parser.add_argument("--attendance-rate", type=float, required=True)
    predict_parser.add_argument("--previous-score", type=float, required=True)
    predict_parser.add_argument("--assignment-completion", type=float, required=True)
    predict_parser.add_argument("--sleep-hours", type=float, required=True)

    args = parser.parse_args()
    if args.command == "train":
        data = pd.read_csv(args.data) if args.data else generate_demo_data()
        model, metrics = train_model(data)
        save_model(model, args.model)
        print(f"Model saved to {args.model}")
        print(
            "Holdout metrics: "
            f"MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}, "
            f"R2={metrics['r2']:.3f}"
        )
        return

    artifact = load_model(args.model)
    row = pd.DataFrame(
        [
            {
                "study_hours_week": args.study_hours_week,
                "attendance_rate": args.attendance_rate,
                "previous_score": args.previous_score,
                "assignment_completion": args.assignment_completion,
                "sleep_hours": args.sleep_hours,
            }
        ],
        columns=FEATURES,
    )
    score = float(artifact["model"].predict(row)[0])
    score = float(np.clip(score, 0, 100))
    if args.json:
        print(json.dumps({"predicted_score": round(score, 1)}))
    else:
        print(f"Predicted final score: {score:.1f}/100")


if __name__ == "__main__":
    main()
