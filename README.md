# Transaction Risk Classifier (Learning Demo)

A beginner-friendly machine learning project that scores synthetic payment-like records for an invented elevated-risk label. It compares logistic regression with a random forest, reports held-out metrics, and shows how changing one input affects a model score relative to training-typical inputs.

> Learning demo only. The generated records are synthetic. This is not a fraud detector for real payments and must not be used to approve, decline, or investigate actual transactions.

## What you will learn

- How to create a reproducible, labeled dataset
- Why fraud-style labels are imbalanced and why accuracy can mislead
- How to split data before fitting preprocessing
- How to build a scikit-learn pipeline for categorical and numeric features
- How to compare precision, recall, F1, and average precision
- How to compare one input at a time with a neutral reference and interpret the resulting score change

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app creates its own deterministic synthetic dataset; no download, account, API key, or private data is needed.

## Project structure

- `app.py` - Streamlit dashboard, model comparison, and interactive example
- `src/data.py` - synthetic transaction generator and schema
- `src/model.py` - preprocessing, training, and evaluation functions
- `requirements.txt` - small set of runtime dependencies

## How the synthetic label works

The data generator creates a weak signal: about 3% of generated records have a positive label. It assigns a higher probability when a record has a large amount, a new account, a device mismatch, an unusual country, or a late-night timestamp. It adds randomness so the label is not a perfect rule. These relationships are intentionally invented for teaching and do not describe Minix Fintech or any real payment system.

## Reading the metrics

The test split is stratified. The dashboard shows positive-class precision and recall, F1, average precision, a no-skill average precision baseline (the positive rate in the held-out test split), and a confusion matrix. With imbalanced labels, a high accuracy score can coexist with poor recall, so compare the other measures too. Results vary with the random sample and are not evidence of production performance.

As a reference check on the generator's weak signal, scoring the labels with the generator's true probabilities gave mean average precision of 0.076 (about 0.08) across seeds 197, 1, 2, 3, and 4, using 6,000 records per seed. This is a synthetic generator check, not a model result on real payment data.

## Interview discussion prompts

1. Why can a model with high precision still miss many risky transactions?
2. What changes would you make if false declines cost more than missed fraud?
3. Why should preprocessing be fitted only on the training split?
4. Which features may be proxies for protected or sensitive attributes?
5. What extra checks would be needed before any real financial deployment?

## Resume bullet (use after you run and understand it)

Built a beginner-focused transaction risk classification demo in Python using scikit-learn and Streamlit; generated reproducible synthetic data, compared logistic regression with a random forest using precision/recall/F1 and average precision, and added a local prediction explanation.

Adjust the wording to match exactly what you implemented and can explain. Do not present the synthetic metrics as real-world results.

## License

MIT. See `LICENSE`.

