import argparse
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REQUIRED_LABELS = {
    "takbeer",
    "qyaam",
    "rukoo3",
    "sujood",
    "jalsa",
    "tashahhud",
}

METADATA_COLUMNS = {"label", "label_ar", "session", "timestamp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Train prayer pose classifier.")
    parser.add_argument(
        "--data",
        default="../data/prayer_poses.csv",
        help="Collected pose CSV file.",
    )
    parser.add_argument(
        "--model-output",
        default="../models/prayer_pose_model.joblib",
        help="Output path for the trained model.",
    )
    parser.add_argument(
        "--labels-output",
        default="../models/prayer_pose_labels.joblib",
        help="Output path for model labels.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of samples used for testing.",
    )
    parser.add_argument(
        "--allow-missing-labels",
        action="store_true",
        help="Train even if one or more required labels are missing.",
    )
    return parser.parse_args()


def load_dataset(data_path):
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data = pd.read_csv(data_path)

    if "label" not in data.columns:
        raise ValueError("Dataset must include a 'label' column.")

    data = data.dropna()
    return data


def validate_labels(data, allow_missing_labels):
    labels = set(data["label"].unique())
    missing_labels = sorted(REQUIRED_LABELS - labels)

    if missing_labels and not allow_missing_labels:
        labels_text = ", ".join(missing_labels)
        raise ValueError(f"Missing required labels: {labels_text}")


def split_features_and_labels(data):
    feature_columns = [
        column for column in data.columns
        if column not in METADATA_COLUMNS
    ]

    features = data[feature_columns]
    labels = data["label"]
    return features, labels


def train_model(features, labels, test_size):
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=42,
        stratify=labels,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    return model, classification_report(y_test, predictions)


def main():
    args = parse_args()
    data_path = Path(args.data)
    model_output = Path(args.model_output)
    labels_output = Path(args.labels_output)

    data = load_dataset(data_path)
    validate_labels(data, args.allow_missing_labels)
    features, labels = split_features_and_labels(data)
    model, report = train_model(features, labels, args.test_size)

    model_output.parent.mkdir(parents=True, exist_ok=True)
    dump(model, model_output)
    dump(sorted(labels.unique()), labels_output)

    print("Label counts:")
    print(labels.value_counts().sort_index().to_string())
    print()
    print("Classification report:")
    print(report)
    print(f"Saved model: {model_output}")
    print(f"Saved labels: {labels_output}")


if __name__ == "__main__":
    main()
