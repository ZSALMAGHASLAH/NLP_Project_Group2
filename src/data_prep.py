"""
data_prep.py - Data loading, cleaning and train/dev/test split
Author: Zainab Saeed Almaghaslah (2230006830)

    download_data(data_dir="data")         -> downloads train.csv / test.csv if missing
    load_splits(data_dir="data", seed=42)  -> (train_df, dev_df, test_df), columns "text", "label"

Steps
1. Load the official BANKING77 train.csv and test.csv; rename "category" -> "label".
2. Light cleaning: strip spaces, collapse repeated spaces. We keep case and punctuation
   for the models (TF-IDF lower-cases by itself; the pretrained encoder expects natural text).
3. Remove exact duplicates (after lower-casing) inside each file.
4. Remove from train any message that also appears in test (7 found), so testing is fair.
5. Hold out a stratified 10% of train as the development set. Duplicates were already
   reduced to one copy, so the same message cannot be in both train and dev.
"""

import os
import re
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"


def download_data(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    for name in ["train.csv", "test.csv", "categories.json"]:
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(BASE_URL + name, path)
            print("Downloaded", path)


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def _key(text):
    """Key used to detect duplicates: lower-case, single spaces."""
    return clean_text(text).lower()


def _load(path):
    df = pd.read_csv(path).rename(columns={"category": "label"})[["text", "label"]]
    df["text"] = df["text"].map(clean_text)
    return df[df["text"] != ""]


def load_splits(data_dir="data", seed=42, dev_size=0.10, verbose=True):
    train_full = _load(os.path.join(data_dir, "train.csv"))
    test_df = _load(os.path.join(data_dir, "test.csv"))
    n_train0, n_test0 = len(train_full), len(test_df)

    # 3. duplicates inside each file
    train_full = train_full[~train_full["text"].map(_key).duplicated()]
    test_df = test_df[~test_df["text"].map(_key).duplicated()]

    # 4. messages shared between train and test -> drop from train
    test_keys = set(test_df["text"].map(_key))
    overlap = train_full["text"].map(_key).isin(test_keys)
    train_full = train_full[~overlap]

    # 5. stratified train / dev split
    train_df, dev_df = train_test_split(train_full, test_size=dev_size,
                                        stratify=train_full["label"], random_state=seed)
    train_df, dev_df, test_df = (d.reset_index(drop=True) for d in (train_df, dev_df, test_df))

    if verbose:
        print(f"Original files : train {n_train0}, test {n_test0}, intents {train_full['label'].nunique()}")
        print(f"Removed        : {n_train0 - len(train_full) - overlap.sum()} train duplicates, "
              f"{n_test0 - len(test_df)} test duplicates, {overlap.sum()} train messages also in test")
        print(f"Final splits   : train {len(train_df)}, dev {len(dev_df)}, test {len(test_df)}")
    return train_df, dev_df, test_df


def class_counts(train_df, dev_df, test_df):
    """Examples per intent in each split (for report Section IV)."""
    counts = pd.DataFrame({"train": train_df["label"].value_counts(),
                           "dev": dev_df["label"].value_counts(),
                           "test": test_df["label"].value_counts()}).fillna(0).astype(int)
    return counts.sort_values("train", ascending=False)
