from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "WELFake_Dataset.csv"
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "welfake_clean.csv"
SUMMARY_FILE = BASE_DIR / "reports" / "dataset_summary.txt"


def main() -> None:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {RAW_FILE}")

    df = pd.read_csv(RAW_FILE)
    initial_rows = len(df)
    null_counts = df.isna().sum().to_dict()

    # Combine title and text so short or missing titles do not lose signal
    title_series = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    text_series = df.get("text", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()

    cleaned = pd.DataFrame(
        {
            "title": title_series,
            "text": text_series,
            "combined_text": (title_series + " " + text_series).str.replace(r"\s+", " ", regex=True).str.strip(),
            "label": pd.to_numeric(df["label"], errors="coerce"),
        }
    )

    cleaned = cleaned.dropna(subset=["label"])
    cleaned["label"] = cleaned["label"].astype(int)
    cleaned = cleaned[cleaned["label"].isin([0, 1])]
    cleaned = cleaned[cleaned["combined_text"].str.len() > 0]
    cleaned = cleaned.drop_duplicates(subset=["combined_text"]).reset_index(drop=True)

    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_FILE, index=False)

    label_counts = cleaned["label"].value_counts().to_dict()
    summary_lines = [
        f"Raw rows: {initial_rows}",
        f"Initial nulls: {null_counts}",
        f"Cleaned rows: {len(cleaned)}",
        f"Label counts (0=Fake, 1=Real): {label_counts}",
        f"Saved processed dataset to: {PROCESSED_FILE}",
    ]
    summary_text = "\n".join(summary_lines)
    SUMMARY_FILE.write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
