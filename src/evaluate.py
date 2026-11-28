"""
evaluate.py - Model evaluation and comparison
Owner: Zainab Saeed Almaghaslah (2230006830)

What this module does
- Checks that the test is fair (no text shared between train / dev / test).
- Scores both methods on the SAME test examples with accuracy and macro-F1.
- Answers our research question by scoring the semantically similar intent
  groups separately and counting confusions between them.
- Saves every result to results/ so the report and slides use the same numbers.

Expected inputs from teammates (the "contract")
- DataFrames with columns ["text", "label"]               (Amal, src/data_prep.py)
- Any fitted model with .predict(list_of_texts) -> labels (Amal and Ibtisam)
"""

import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

RESULTS_DIR = "results"

# Groups of intents that share meaning and vocabulary (our challenge profile).
# The first pair comes from the approved proposal; the others share the same kind of overlap
# (several were among the most frequent confusions in our first test runs).
SIMILAR_INTENT_GROUPS = {
    "card delivery": ["card_arrival", "card_delivery_estimate"],
    "card not usable": ["card_not_working", "declined_card_payment", "card_acceptance"],
    "virtual card": ["getting_virtual_card", "get_disposable_virtual_card", "virtual_card_not_working"],
    "physical card": ["get_physical_card", "order_physical_card", "getting_spare_card"],
    "top-up problems": ["top_up_failed", "top_up_reverted", "pending_top_up"],
    "transfer status": ["pending_transfer", "transfer_not_received_by_recipient", "balance_not_updated_after_bank_transfer"],
    "card security": ["compromised_card", "lost_or_stolen_card", "card_payment_not_recognised"],
    "identity verification": ["verify_my_identity", "why_verify_identity", "unable_to_verify_identity"],
}


def _normalise(text):
    """Lower-case and collapse spaces so near-identical messages count as duplicates."""
    return re.sub(r"\s+", " ", str(text).lower().strip())


def check_fair_split(train_df, dev_df, test_df):
    """Fail loudly if any message appears in more than one split."""
    sets = {name: set(df["text"].map(_normalise))
            for name, df in [("train", train_df), ("dev", dev_df), ("test", test_df)]}
    overlaps = {
        "train-dev": len(sets["train"] & sets["dev"]),
        "train-test": len(sets["train"] & sets["test"]),
        "dev-test": len(sets["dev"] & sets["test"]),
    }
    print("Split sizes:", {k: len(v) for k, v in [("train", train_df), ("dev", dev_df), ("test", test_df)]})
    print("Overlapping messages:", overlaps)
    if any(overlaps.values()):
        raise ValueError("Data leakage: the same message appears in two splits. "
                         "Fix src/data_prep.py before evaluating.")
    print("Fair split check passed: no message is shared between splits.")
    return overlaps


def compute_metrics(y_true, y_pred):
    """Accuracy and macro-F1 (macro-F1 gives each of the 77 intents equal weight)."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def evaluate_models(models, test_df):
    """
    models: dict like {"TF-IDF + LR": tfidf_model, "MiniLM + LR": embed_model}
    Returns (metrics table, predictions table). Every model sees identical test texts.
    """
    texts = test_df["text"].tolist()
    y_true = test_df["label"].tolist()
    preds = pd.DataFrame({"text": texts, "true_label": y_true})
    rows = []
    for name, model in models.items():
        y_pred = list(model.predict(texts))
        preds[name] = y_pred
        rows.append({"method": name, **compute_metrics(y_true, y_pred)})
    metrics = pd.DataFrame(rows).set_index("method")
    return metrics, preds


def similar_intent_scores(preds, model_names, groups=SIMILAR_INTENT_GROUPS):
    """
    Research question: which method separates similar intents better?
    For each group, score only test messages whose true label is in that group:
    - group macro-F1 across the group's intents
    - within-group confusions: predicted a DIFFERENT intent from the SAME group
    """
    rows = []
    for group, labels in groups.items():
        mask = preds["true_label"].isin(labels)
        sub = preds[mask]
        if sub.empty:
            continue
        row = {"group": group, "n_test": int(mask.sum())}
        for name in model_names:
            f1 = f1_score(sub["true_label"], sub[name], labels=labels, average="macro", zero_division=0)
            confused = ((sub[name] != sub["true_label"]) & sub[name].isin(labels)).sum()
            row[f"{name} | group F1"] = round(float(f1), 4)
            row[f"{name} | within-group errors"] = int(confused)
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def top_confused_pairs(preds, model_name, k=10):
    """Most frequent (true -> predicted) mistakes for one model."""
    wrong = preds[preds[model_name] != preds["true_label"]]
    return (wrong.groupby(["true_label", model_name]).size()
            .sort_values(ascending=False).head(k)
            .rename("count").reset_index()
            .rename(columns={model_name: "predicted_label"}))


def mcnemar_test(preds, name_a, name_b):
    """
    Are the two methods' error rates really different on the same test set?
    Exact McNemar test: only examples where exactly one model is correct count.
    """
    a_ok = preds[name_a] == preds["true_label"]
    b_ok = preds[name_b] == preds["true_label"]
    only_a = int((a_ok & ~b_ok).sum())
    only_b = int((~a_ok & b_ok).sum())
    n = only_a + only_b
    p = binomtest(only_a, n, 0.5).pvalue if n else 1.0
    return {"only_" + name_a + "_correct": only_a, "only_" + name_b + "_correct": only_b,
            "p_value": round(float(p), 6)}


def plot_comparison(metrics, path=os.path.join(RESULTS_DIR, "fig_metrics.png")):
    """Grouped bar chart of accuracy and macro-F1 (Figure for report and slides)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(metrics.columns))
    width = 0.8 / len(metrics)
    for i, (name, row) in enumerate(metrics.iterrows()):
        bars = ax.bar(x + i * width - 0.4 + width / 2, row.values, width, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, ["Accuracy", "Macro-F1"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score on test set")
    ax.set_title("BANKING77 test set: method comparison")
    ax.legend(loc="upper center", ncol=len(metrics), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig


def plot_group_confusion(preds, model_name, labels,
                         path=None):
    """Confusion matrix restricted to one group of similar intents."""
    sub = preds[preds["true_label"].isin(labels)]
    pred = sub[model_name].where(sub[model_name].isin(labels), "other")
    cols = labels + ["other"]
    cm = confusion_matrix(sub["true_label"], pred, labels=cols)[: len(labels)]
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2, 1.1 * len(labels) + 1.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(model_name, fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def save_results(metrics, preds, group_scores, extra=None):
    """Write all results so the report, slides and notebook agree."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"))
    preds.to_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), index=False)
    group_scores.to_csv(os.path.join(RESULTS_DIR, "similar_intent_scores.csv"))
    summary = {"metrics": metrics.to_dict(orient="index")}
    if extra:
        summary.update(extra)
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved to results/: metrics.csv, test_predictions.csv, "
          "similar_intent_scores.csv, summary.json")


def per_class_report(preds, model_name):
    """Per-intent precision / recall / F1 table for one model."""
    rep = classification_report(preds["true_label"], preds[model_name],
                                output_dict=True, zero_division=0)
    return (pd.DataFrame(rep).T.drop(["accuracy", "macro avg", "weighted avg"])
            .sort_values("f1-score"))
