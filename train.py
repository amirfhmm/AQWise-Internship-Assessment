import json
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

from config import (
    FEATURE_COLUMNS,
    LABELS,
    MIN_ASSESSMENT_SAMPLES,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_SEED,
    RESULT_PATH,
)
from dataset import DatasetError
from utils import atomic_write, preprocess_landmarks, utc_timestamp


# Training data and classifier
def training_data(dataset):
    if not dataset.complete:
        raise DatasetError("Finish all five recording sessions before training.")
    if any(dataset.counts()[label] < MIN_ASSESSMENT_SAMPLES for label in LABELS):
        raise DatasetError("Collect at least 50 valid samples for every gesture.")

    records = pd.DataFrame(dataset.samples)
    raw_coordinates = records.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    features = np.vstack([preprocess_landmarks(row) for row in raw_coordinates])
    return features, records["label"].to_numpy(), records["session_id"].to_numpy()


def new_classifier():
    return RandomForestClassifier(n_estimators=150, random_state=RANDOM_SEED, n_jobs=1)


# Session-based evaluation
def evaluate(features, labels, groups, sessions, progress):
    splitter = LeaveOneGroupOut()
    folds = list(splitter.split(features, labels, groups))
    folds.sort(key=lambda fold: int(sessions[groups[fold[1][0]]]["session_number"]))
    predictions = np.empty_like(labels)
    held_out_sessions = []

    for number, (train_rows, test_rows) in enumerate(folds, start=1):
        session_id = groups[test_rows[0]]
        if session_id in groups[train_rows]:
            raise DatasetError("The same recording appears in both parts of a fold.")

        session = sessions[session_id]
        progress(f"Evaluating session {number} of {len(folds)}", number - 1)
        classifier = new_classifier()
        classifier.fit(features[train_rows], labels[train_rows])
        predictions[test_rows] = classifier.predict(features[test_rows])
        accuracy = accuracy_score(labels[test_rows], predictions[test_rows])
        held_out_sessions.append({
            "session_id": session_id,
            "session_number": int(session["session_number"]),
            "suggested_condition": session["suggested_condition"],
            "test_samples": len(test_rows),
            "accuracy": float(accuracy),
        })

    fold_accuracies = [fold["accuracy"] for fold in held_out_sessions]
    matrix = confusion_matrix(labels, predictions, labels=LABELS)
    return {
        "evaluation": "Leave-One-Group-Out by recording session",
        "sample_count": len(labels),
        "session_count": len(folds),
        "mean_accuracy": float(np.mean(fold_accuracies)),
        "held_out_sessions": held_out_sessions,
        "classification_report": classification_report(
            labels, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix": matrix.tolist(),
    }


def train_model(dataset, progress):
    dataset.verify_unchanged()
    features, labels, groups = training_data(dataset)
    sessions = {row["session_id"]: row for row in dataset.latest.values()}
    report = evaluate(features, labels, groups, sessions, progress)
    report["created_at"] = utc_timestamp()
    report["dataset_fingerprint"] = dataset.fingerprint

    progress("Fitting the live model on all samples", len(sessions))
    classifier = new_classifier()
    classifier.fit(features, labels)
    dataset.verify_unchanged()

    bundle = {"version": MODEL_VERSION, "classifier": classifier, "report": report}
    model_bytes = pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)
    atomic_write(RESULT_PATH, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    atomic_write(MODEL_PATH, model_bytes)
    return report


# Saved model status and live prediction
def load_model(dataset):
    if not MODEL_PATH.is_file():
        return None, "No trained model"

    try:
        # Load only the locally generated model. Pickle files must be trusted.
        with MODEL_PATH.open("rb") as file:
            bundle = pickle.load(file)
        report = bundle["report"]
        classifier = bundle["classifier"]
        if bundle["version"] != MODEL_VERSION or not isinstance(
            classifier, RandomForestClassifier
        ):
            return None, "Model incompatible · retrain"
        if report["dataset_fingerprint"] != dataset.fingerprint or not dataset.complete:
            return None, "Model outdated · retrain"
        if (set(classifier.classes_) != set(LABELS)
                or classifier.n_features_in_ != len(FEATURE_COLUMNS)):
            return None, "Model incompatible · retrain"
    except (OSError, pickle.PickleError, EOFError, ImportError, KeyError, TypeError,
            AttributeError, ValueError):
        return None, "Model unreadable · retrain"

    return bundle, "Model ready"


def predict(classifier, coordinates):
    features = preprocess_landmarks(coordinates)
    probabilities = classifier.predict_proba([features])[0]
    best = int(np.argmax(probabilities))
    return classifier.classes_[best], float(probabilities[best])