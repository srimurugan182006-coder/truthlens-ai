# TruthLens AI — Multilingual Fake News & File Verifier

TruthLens AI is a hybrid misinformation detection web application that combines a trained Machine Learning classifier with Live Google News retrieval and Gemini AI reasoning. It supports pasted messages, questions in English, Tamil, and Tanglish, and uploaded documents (`.txt`, `.csv`, `.pdf`).

## Key Features
* **ML Linguistic Classifier:** Trained on 63,673 cleaned news articles from the WELFake dataset using `TF-IDF` (unigrams & bigrams) + `Logistic Regression` (**95.78% test accuracy**, 0.96 F1-score).
* **Live News RAG Verification:** Cleans user claims (handling typos, Tamil, and Tanglish), queries live Google News RSS, ranks matching headlines, and generates a single clear verdict (`REAL`, `FAKE`, or `UNVERIFIED`) with clickable news links.
* **Document Verification:** Extracts and analyzes text from `.txt`, `.csv`, and `.pdf` uploads.
* **Instant Share Receiver:** Supports URL-based message sharing (`/?text=...`) with automated verification and toast notifications.

## How to Run Locally
1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
