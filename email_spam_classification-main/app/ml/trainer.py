from sklearn.metrics import make_scorer
from datetime import datetime
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.config import Config
from app.ml.preprocessing import preprocess_text


def _model_dir() -> Path:
    return Path(Config.MODEL_DIR)


def train_model(dataset):
    """
    Train model từ dataset.

    dataset:
        List các object có:
        - email_content
        - label
    """



    texts = []
    labels = []

    for record in dataset:

        if not record.email_content:
            continue

        if record.label not in ["SPAM", "NOT_SPAM"]:
            continue

        texts.append(
            preprocess_text(record.email_content)
        )

        labels.append(record.label)

    if len(texts) < 2:
        raise ValueError(
            "Dataset must contain at least 2 valid records."
        )

    if len(set(labels)) < 2:
        raise ValueError(
            "Dataset must contain both SPAM and NOT_SPAM labels."
        )

    

    smallest_class_count = min(labels.count(label) for label in set(labels))
    n_splits = max(2, min(5, smallest_class_count))

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    param_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1],
        "clf__C": [1, 10, 50]
    }

    spam_f1_scorer = make_scorer(f1_score, pos_label="SPAM", zero_division=0)

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring=spam_f1_scorer
    )

    grid_search.fit(texts, labels)

    best_pipeline = grid_search.best_estimator_
    vectorizer = best_pipeline.named_steps["tfidf"]
    model = best_pipeline.named_steps["clf"]

    X_tfidf = vectorizer.transform(texts)

    

    y_pred = cross_val_predict(
        model,
        X_tfidf,
        labels,
        cv=cv
    )

    accuracy = accuracy_score(
        labels,
        y_pred
    )

    precision = precision_score(
        labels,
        y_pred,
        pos_label="SPAM",
        zero_division=0
    )

    recall = recall_score(
        labels,
        y_pred,
        pos_label="SPAM",
        zero_division=0
    )

    f1 = f1_score(
        labels,
        y_pred,
        pos_label="SPAM",
        zero_division=0
    )

    confusion = confusion_matrix(
        labels,
        y_pred,
        labels=["SPAM", "NOT_SPAM"]
    )

   

    model.fit(X_tfidf, labels)

    model_dir = _model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)

    model_version = generate_model_version()

    model_path = model_dir / f"spam_model_{model_version}.joblib"

    joblib.dump(
        {
            "model": model,
            "vectorizer": vectorizer,
            "version": model_version
        },
        model_path
    )

    return {
        "model_name": "LogisticRegression",
        "model_version": model_version,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": confusion.tolist(),
        "trained_at": datetime.now(),
        "model_path": str(model_path)
    }


def generate_model_version():
    """
    Sinh version cho model.

    Ví dụ:
        20260818_191500
    """

    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")