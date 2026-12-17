# Credit Card Fraud Detector

284,807 real card transactions, only 492 of them fraud. A model that answers "not fraud" every single time scores **99.8% accuracy** and catches nothing. This project shows why accuracy lies on imbalanced data, what actually fixes it, and turns the result into a review queue a fraud analyst could use.

**Live demo:** [https://minahil-fraud-detector.streamlit.app](https://minahil-fraud-detector.streamlit.app) · **Stack:** Python, pandas, scikit-learn, imbalanced-learn (SMOTE), Streamlit

![App: review queue with frauds caught, false alarms and money saved](docs/app_review_queue.jpg)

## Results

| On the held-out test set (56,962 transactions, 98 frauds) | |
|---|---|
| Frauds caught (recall) | **84 of 98 (86%)** |
| Alerts that were real fraud (precision) | **82%** |
| False alarms | 19 out of 56,864 legitimate transactions (0.03%) |
| Fraud money caught | **$8,813 of $10,645 (83%)** |
| PR-AUC | 0.86 |

Final model: Random Forest, alert threshold 0.265 (chosen on the validation set, never the test set).

## Why accuracy lies

![Accuracy vs recall](reports/figures/04_accuracy_vs_recall.png)

Every model sits at 97-99.9% accuracy, including the useless one. The numbers that matter:

- **Recall:** of all real frauds, how many did we catch?
- **Precision:** of all alerts, how many were real fraud? Every false alarm is a blocked card and an annoyed customer.
- **PR-AUC:** precision and recall across every threshold, in one number. On data this imbalanced it's far more honest than ROC-AUC.

## What I compared

Logistic Regression and Random Forest, each with four ways to handle the imbalance. Resampling runs inside an imbalanced-learn pipeline, so SMOTE and undersampling only ever touch training data, never validation or test (resampling before the split is a common leak that inflates scores).

Validation set, default 0.5 threshold:

| Model | Imbalance fix | Accuracy | Precision | Recall | F1 | PR-AUC |
|:--|:--|--:|--:|--:|--:|--:|
| Always "not fraud" | none | 0.998 | 0.000 | 0.000 | 0.000 | 0.002 |
| Logistic Regression | none | 0.999 | 0.850 | 0.515 | 0.642 | 0.713 |
| Logistic Regression | class weights | 0.974 | 0.057 | 0.899 | 0.107 | 0.669 |
| Logistic Regression | undersampling | 0.956 | 0.034 | 0.889 | 0.066 | 0.317 |
| Logistic Regression | SMOTE | 0.974 | 0.056 | 0.879 | 0.104 | 0.675 |
| Random Forest | none | 0.999 | 0.922 | 0.717 | 0.807 | **0.810** |
| Random Forest | class weights | 0.999 | 0.922 | 0.717 | 0.807 | 0.810 |
| Random Forest | undersampling | 0.974 | 0.057 | 0.879 | 0.107 | 0.697 |
| Random Forest | SMOTE | 0.999 | 0.865 | 0.778 | 0.819 | 0.803 |

![Precision and recall by strategy](reports/figures/05_precision_recall_by_strategy.png)

## What I learned

1. **Fixing the imbalance makes recall jump, but check precision.** SMOTE took Logistic Regression from 52% to 88% recall. It also dropped precision from 85% to 6%: about 17 false alarms for every real fraud. Undersampling was worse, because it throws away 99.8% of the legitimate transactions.
2. **Random Forest handled the imbalance better on its own.** With no resampling it had the best PR-AUC (0.81). SMOTE moved recall from 72% to 78% while keeping precision at 87%, a much better trade than with Logistic Regression.
3. **The threshold is a business decision.** Moving the threshold from 0.5 to 0.265 on the final model catches 84 frauds instead of 79, at the cost of 15 more false alarms (19 instead of 4). F1 on the test set is actually a bit higher at 0.5 (0.87 vs 0.84): with only 98 test frauds the best threshold is noisy. I kept 0.265 because an average fraud here costs more than reviewing a few extra transactions, but a bank would set it from its own costs. The app has a slider for exactly this.

![Threshold trade-off](reports/figures/08_threshold_tradeoff.png)

## The data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): two days of European cardholder transactions (September 2013), from the Machine Learning Group at ULB. For privacy, the bank transformed 28 features with PCA (V1-V28), so they have no human-readable meaning; only Amount and Time are raw. Fraud transactions are smaller than legitimate ones (median $9.25 against $22), a common pattern of card testing.

Honest limits: the anonymised features mean the model can't say "flagged because the merchant is new". A real deployment would add merchant, location and customer history. The split is random and stratified (60/20/20); with real production data I'd also test on a later time period, since fraud patterns change.

## The app

`app.py` is a Streamlit review queue:

- Scores a batch of transactions (a 2,998-row sample of real test transactions is built in, or upload your own CSV).
- A threshold slider shows frauds caught, false alarms, fraud money caught and missed, updating live.
- Download the flagged transactions as a review queue.
- Tabs explaining why accuracy lies, plus the full model comparison.

## Run it yourself

```bash
git clone https://github.com/minahil-siddique/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv .venv
.venv\Scripts\activate          # on Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt  # just the app
streamlit run app.py

pip install -r requirements-train.txt  # to retrain (downloads the 150 MB dataset on first run)
python train.py
```

## Project structure

```
app.py                        Streamlit review-queue app
train.py                      exploration, 8 model/imbalance combinations, threshold, figures
fraud/data.py                 data loading (with row-count check) and preprocessing
models/                       final model + metadata (threshold, test scores)
reports/figures/              all charts
reports/metrics.json          every number in this README
data/sample_transactions.csv  every test fraud + 2,900 legitimate test transactions, for the app
```

---

Built by **Minahil Siddique**, machine learning engineer. Need fraud detection, churn prediction or another model on your own data? [Connect on LinkedIn](https://www.linkedin.com/in/minahil-siddique-a9529a24b).
