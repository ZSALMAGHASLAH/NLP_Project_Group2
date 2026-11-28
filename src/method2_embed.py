"""
method2_embed.py - Method 2 (pretrained): sentence embeddings + Logistic Regression
Author: Zainab Saeed Almaghaslah (2230006830)

    train_embedding(train_df, dev_df, save_path) -> fitted sklearn Pipeline (raw text in, label out)

The pretrained encoder all-MiniLM-L6-v2 (sentence-transformers, 384-dim vectors) is used as is
(no fine-tuning). Logistic Regression is trained on the vectors; C is chosen on dev macro-F1.
Embeddings are computed once and reused during the search, which keeps training fast.
The saved file stores only the encoder NAME; the weights are reloaded from the
sentence-transformers cache when the model is loaded again.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
C_GRID = [1, 10, 30, 100]


class SentenceEncoder(BaseEstimator, TransformerMixin):
    """sklearn wrapper: list of texts -> matrix of normalised sentence embeddings."""

    def __init__(self, model_name=ENCODER_NAME, batch_size=64):
        self.model_name = model_name
        self.batch_size = batch_size

    def _encoder(self):
        if getattr(self, "_model", None) is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self._encoder().encode(list(X), batch_size=self.batch_size,
                                      normalize_embeddings=True, show_progress_bar=False)

    def __getstate__(self):          # do not pickle the weights
        state = self.__dict__.copy()
        state.pop("_model", None)
        return state


def train_embedding(train_df, dev_df, save_path="models/embed_lr.joblib", verbose=True):
    encoder = SentenceEncoder()
    if verbose:
        print("Encoding training and development messages with", ENCODER_NAME, "...")
    X_train = encoder.transform(train_df["text"])
    X_dev = encoder.transform(dev_df["text"])

    rows = []
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=3000).fit(X_train, train_df["label"])
        f1 = f1_score(dev_df["label"], clf.predict(X_dev), average="macro")
        rows.append({"C": C, "dev_macro_f1": round(f1, 4)})
    search = pd.DataFrame(rows).sort_values("dev_macro_f1", ascending=False)
    best_C = int(search.iloc[0]["C"])
    if verbose:
        print("Development-set search (macro-F1):")
        print(search.to_string(index=False))
        print(f"\nChosen: C={best_C}")

    clf = LogisticRegression(C=best_C, max_iter=3000).fit(X_train, train_df["label"])
    model = Pipeline([("encoder", encoder), ("clf", clf)])   # already fitted; raw text -> label
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    joblib.dump(model, save_path)
    if verbose:
        print("Saved", save_path)
    return model
