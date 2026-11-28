"""
method1_tfidf.py - Method 1 (traditional): TF-IDF word n-grams + Logistic Regression
Author: Zainab Saeed Almaghaslah (2230006830)

    train_tfidf(train_df, dev_df, save_path) -> fitted sklearn Pipeline (raw text in, label out)

Settings are chosen on the development set by macro-F1 (the test set is never used here).
The final model is refit on the training set with the best settings and saved with joblib.
"""

import itertools
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

PARAM_GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "C": [1, 10, 30],
}


def build_tfidf(ngram_range=(1, 2), C=10):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=ngram_range,
                                  sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(C=C, max_iter=3000)),
    ])


def train_tfidf(train_df, dev_df, save_path="models/tfidf_lr.joblib", verbose=True):
    rows = []
    for ngram_range, C in itertools.product(PARAM_GRID["ngram_range"], PARAM_GRID["C"]):
        model = build_tfidf(ngram_range, C).fit(train_df["text"], train_df["label"])
        f1 = f1_score(dev_df["label"], model.predict(dev_df["text"]), average="macro")
        rows.append({"ngram_range": ngram_range, "C": C, "dev_macro_f1": round(f1, 4)})
    search = pd.DataFrame(rows).sort_values("dev_macro_f1", ascending=False)
    best = search.iloc[0]
    if verbose:
        print("Development-set search (macro-F1):")
        print(search.to_string(index=False))
        print(f"\nChosen: ngram_range={best['ngram_range']}, C={best['C']}")

    model = build_tfidf(tuple(best["ngram_range"]), int(best["C"]))
    model.fit(train_df["text"], train_df["label"])
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    joblib.dump(model, save_path)
    if verbose:
        print("Saved", save_path)
    return model
