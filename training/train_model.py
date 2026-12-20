from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "welfake_clean.csv"
MODEL_PATH = BASE_DIR / "models" / "fake_news_model.joblib"
METRICS_PATH = BASE_DIR / "reports" / "metrics.txt"


def main() -> None:
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {PROCESSED_FILE}. Run training/prepare_data.py first."
        )

    df = pd.read_csv(PROCESSED_FILE).dropna(subset=["combined_text", "label"])
    x = df["combined_text"].astype(str)
    y = df["label"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    stop_words="english",
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Fake (0)", "Real (1)"])

    output_text = (
        f"Dataset rows used: {len(df)}\n"
        f"Train size: {len(x_train)} | Test size: {len(x_test)}\n"
        f"Test Accuracy: {acc:.4f}\n\n"
        f"Confusion Matrix [rows=Actual 0/1, cols=Predicted 0/1]:\n{cm}\n\n"
        f"Classification Report:\n{report}"
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(output_text, encoding="utf-8")

    print(output_text)
    print(f"\nSaved trained model to: {MODEL_PATH}")
    print(f"Saved evaluation report to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
