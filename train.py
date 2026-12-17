"""Credit card fraud: why accuracy lies, and what fixes it.

    python train.py      (about 5-10 minutes on a laptop CPU)

1. Explore the imbalance (492 frauds in 284,807 transactions).
2. Split 60/20/20 (train / validation / test), stratified so each part keeps the 0.17% fraud rate.
3. Train Logistic Regression and Random Forest, each with four ways of handling the imbalance:
   nothing, class weights, random undersampling, SMOTE. Resampling happens inside the
   pipeline, so it only ever touches training data, never validation or test.
4. Compare on precision, recall, F1 and PR-AUC, not accuracy.
5. Pick the best model on validation PR-AUC, tune its threshold on validation,
   and report the untouched test set once.
"""

import json
import os
import warnings
from datetime import date

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from fraud.data import FEATURES, ROOT, TARGET, build_preprocessor, load

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
SEED = 42
FIG_DIR, MODEL_DIR, REPORT_DIR = ROOT / "reports" / "figures", ROOT / "models", ROOT / "reports"
sns.set_theme(style="whitegrid")
STRATEGIES = ["No fix", "Class weights", "Undersampling", "SMOTE"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=130)
    plt.close(fig)


def scores(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
    }


def make_model(name, strategy):
    weights = "balanced" if strategy == "Class weights" else None
    if name == "Logistic Regression":
        model = LogisticRegression(max_iter=3000, class_weight=weights)
    else:
        model = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED,
            class_weight="balanced_subsample" if weights else None,
        )
    steps = [("prep", build_preprocessor())]
    if strategy == "Undersampling":
        steps.append(("resample", RandomUnderSampler(random_state=SEED)))
    elif strategy == "SMOTE":
        steps.append(("resample", SMOTE(random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def explore(df):
    n_fraud, n = int(df[TARGET].sum()), len(df)
    facts = {"transactions": n, "frauds": n_fraud, "fraud_rate": n_fraud / n,
             "median_amount": df.groupby(TARGET)["Amount"].median().to_dict(),
             "fraud_amount_total": float(df.loc[df[TARGET] == 1, "Amount"].sum())}

    fig, ax = plt.subplots(figsize=(5.5, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["Legitimate", "Fraud"], counts.values, color=["#4C72B0", "#C44E52"])
    ax.set_yscale("log")
    for i, v in enumerate(counts.values):
        ax.text(i, v * 1.15, f"{v:,}\n({v / n:.2%})", ha="center", va="bottom")
    ax.set(title="Only 0.17% of transactions are fraud", ylabel="Transactions (log scale)", ylim=(1, n * 8))
    save(fig, "01_class_imbalance.png")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for cls, label, color in [(0, "Legitimate", "#4C72B0"), (1, "Fraud", "#C44E52")]:
        sns.kdeplot(np.log1p(df.loc[df[TARGET] == cls, "Amount"]), ax=ax, label=label, color=color, fill=True, common_norm=False)
    ax.set(title="Transaction amounts (log scale)", xlabel="log(1 + amount)")
    ax.legend()
    save(fig, "02_amount_by_class.png")

    if "Time" in df:
        hour = (df["Time"] // 3600 % 24).astype(int)
        rate = df.groupby(hour)[TARGET].mean() * 100
        facts["fraud_rate_by_hour_max"] = {"hour": int(rate.idxmax()), "rate_pct": float(rate.max())}
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.bar(rate.index, rate.values, color="#C44E52")
        ax.axhline(facts["fraud_rate"] * 100, ls="--", c="grey", label="average")
        ax.set(title="Fraud rate by hour (hours since the data starts)", xlabel="Hour", ylabel="Fraud rate (%)")
        ax.legend()
        save(fig, "03_fraud_rate_by_hour.png")
    return facts


def main():
    for d in (FIG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    df = load()
    print("1. Exploring")
    facts = explore(df)

    X, y = df[FEATURES], df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
    print(f"   train {len(X_train):,} ({y_train.sum()} fraud) | val {len(X_val):,} ({y_val.sum()}) | test {len(X_test):,} ({y_test.sum()})")

    # The model that never says fraud: the reason accuracy lies.
    dummy = scores(y_val, np.zeros(len(y_val)))
    dummy["pr_auc"] = float(y_val.mean())
    rows = [{"model": "Always 'not fraud'", "strategy": "-", **dummy}]

    print("2-4. Logistic Regression and Random Forest, four imbalance strategies each")
    fitted, val_proba = {}, {}
    for name in ["Logistic Regression", "Random Forest"]:
        for strategy in STRATEGIES:
            pipe = make_model(name, strategy).fit(X_train, y_train)
            proba = pipe.predict_proba(X_val)[:, 1]
            key = f"{name} + {strategy}"
            fitted[key], val_proba[key] = pipe, proba
            rows.append({"model": name, "strategy": strategy, **scores(y_val, proba)})
            r = rows[-1]
            print(f"   {key:<38} precision {r['precision']:.3f}  recall {r['recall']:.3f}  PR-AUC {r['pr_auc']:.3f}")
    table = pd.DataFrame(rows)

    # Accuracy vs recall: the picture that explains the whole project.
    pick = table[(table["strategy"].isin(["-", "No fix", "SMOTE"]))]
    labels = [m if s == "-" else f"{m.replace('Logistic Regression', 'Log. Reg.')}\n{s}" for m, s in zip(pick["model"], pick["strategy"])]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(pick))
    ax.bar(x - 0.2, pick["accuracy"] * 100, 0.4, label="Accuracy", color="#8C8C8C")
    ax.bar(x + 0.2, pick["recall"] * 100, 0.4, label="Recall (frauds caught)", color="#C44E52")
    for i, (a, r) in enumerate(zip(pick["accuracy"], pick["recall"])):
        ax.text(i - 0.2, a * 100 + 1, f"{a:.1%}", ha="center", fontsize=8)
        ax.text(i + 0.2, r * 100 + 1, f"{r:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set(ylim=(0, 112), ylabel="%", title="Accuracy barely moves. Recall tells the real story.")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    save(fig, "04_accuracy_vs_recall.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metric in zip(axes, ["precision", "recall"]):
        sub = table[table["strategy"] != "-"].pivot(index="strategy", columns="model", values=metric).loc[STRATEGIES]
        sub.plot.bar(ax=ax, color=["#4C72B0", "#55A868"], rot=0)
        ax.set(title=f"{metric.capitalize()} at the default 0.5 threshold", xlabel="", ylim=(0, 1.05))
    save(fig, "05_precision_recall_by_strategy.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for key, proba in val_proba.items():
        p, r, _ = precision_recall_curve(y_val, proba)
        ax.plot(r, p, lw=1.4, label=f"{key} ({average_precision_score(y_val, proba):.2f})",
                ls="-" if key.startswith("Random") else "--")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (validation, PR-AUC in brackets)")
    ax.legend(fontsize=7, loc="lower left")
    save(fig, "06_pr_curves.png")

    print("5. Final model and threshold")
    best_key = max(val_proba, key=lambda k: average_precision_score(y_val, val_proba[k]))
    best = fitted[best_key]
    p, r, t = precision_recall_curve(y_val, val_proba[best_key])
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    threshold = float(round(t[int(np.argmax(f1[:-1]))], 3))

    proba_test = best.predict_proba(X_test)[:, 1]
    pred = (proba_test >= threshold).astype(int)
    amount = X_test["Amount"].values
    is_fraud = y_test.values == 1
    final = {
        "model": best_key, "threshold": threshold,
        "test_at_0.5": scores(y_test, proba_test), "test_at_threshold": scores(y_test, proba_test, threshold),
        "caught": int((pred[is_fraud] == 1).sum()), "missed": int((pred[is_fraud] == 0).sum()),
        "false_alarms": int((pred[~is_fraud] == 1).sum()), "legit_total": int((~is_fraud).sum()),
        "fraud_amount_total": float(amount[is_fraud].sum()),
        "fraud_amount_caught": float(amount[is_fraud & (pred == 1)].sum()),
    }

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Legitimate", "Fraud"], cmap="Reds", ax=ax, colorbar=False)
    ax.set(title=f"Test set, threshold {threshold}")
    save(fig, "07_confusion_matrix.png")

    grid = np.linspace(0.01, 0.99, 99)
    prec = [precision_score(y_val, val_proba[best_key] >= g, zero_division=0) for g in grid]
    rec = [recall_score(y_val, val_proba[best_key] >= g) for g in grid]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(grid, prec, label="Precision")
    ax.plot(grid, rec, label="Recall")
    ax.axvline(threshold, ls="--", c="grey", label=f"chosen {threshold}")
    ax.set(xlabel="Threshold", title="Moving the threshold trades false alarms for missed fraud")
    ax.legend()
    save(fig, "08_threshold_tradeoff.png")

    model = best.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=FEATURES)
        label = "Random Forest feature importance"
    else:
        imp = pd.Series(np.abs(model.coef_[0]), index=FEATURES)
        label = "Logistic Regression |coefficient|"
    imp = imp.sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.plot.barh(ax=ax, color="#C44E52")
    ax.set(title=f"What the model looks at ({label})")
    save(fig, "09_feature_importance.png")
    top_features = imp.sort_values(ascending=False).round(4).to_dict()

    joblib.dump(best, MODEL_DIR / "fraud_model.joblib", compress=3)
    meta = {"model": best_key, "threshold": threshold, "features": FEATURES, "trained_on": str(date.today()),
            "test_metrics": final["test_at_threshold"], "train_rows": len(X_train)}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))

    # Small sample for the app: every test fraud plus random legitimate test transactions.
    test = X_test.assign(Class=y_test.values)
    sample = pd.concat([test[test[TARGET] == 1], test[test[TARGET] == 0].sample(2900, random_state=SEED)])
    sample = sample.sample(frac=1, random_state=SEED).round(6)
    sample.insert(0, "transaction_id", [f"T{i:05d}" for i in range(len(sample))])
    sample.to_csv(ROOT / "data" / "sample_transactions.csv", index=False)

    report = {"data": facts, "validation_comparison": table.to_dict(orient="records"), "final": final, "top_features": top_features}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    show = table.rename(columns=str.capitalize).rename(columns={"Pr_auc": "PR-AUC", "Roc_auc": "ROC-AUC"})
    (REPORT_DIR / "model_comparison.md").write_text(show.to_markdown(index=False, floatfmt=".3f"))

    t = final["test_at_threshold"]
    print(f"\nFinal: {best_key}, threshold {threshold}")
    print(f"Test: precision {t['precision']:.3f} recall {t['recall']:.3f} F1 {t['f1']:.3f} PR-AUC {t['pr_auc']:.3f}")
    print(f"Caught {final['caught']}/{final['caught'] + final['missed']} frauds, {final['false_alarms']} false alarms "
          f"out of {final['legit_total']:,} legitimate; ${final['fraud_amount_caught']:,.0f} of ${final['fraud_amount_total']:,.0f} fraud caught")


if __name__ == "__main__":
    main()
