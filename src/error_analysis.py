"""
error_analysis.py - Selecting wrong predictions to explain
Author: Zainab Saeed Almaghaslah (2230006830)

    error_overview(preds, a, b)          -> how many test messages each method got wrong / right
    pick_error_cases(preds, n=3, groups) -> wrong predictions to discuss in the report

The cases come from our similar-intent groups where possible, so they relate to the research
question. We take one case of each type: both methods wrong, only method A wrong, only method B wrong.
"""

import pandas as pd


def error_overview(preds, a, b):
    a_ok = preds[a] == preds["true_label"]
    b_ok = preds[b] == preds["true_label"]
    return pd.Series({
        "both correct": int((a_ok & b_ok).sum()),
        f"only {a} wrong": int((~a_ok & b_ok).sum()),
        f"only {b} wrong": int((a_ok & ~b_ok).sum()),
        "both wrong": int((~a_ok & ~b_ok).sum()),
    }, name="test messages")


def pick_error_cases(preds, n=3, groups=None, seed=42):
    a, b = [c for c in preds.columns if c not in ("text", "true_label")][:2]
    a_ok = preds[a] == preds["true_label"]
    b_ok = preds[b] == preds["true_label"]
    pools = {
        "both wrong": preds[~a_ok & ~b_ok],
        f"only {a} wrong": preds[~a_ok & b_ok],
        f"only {b} wrong": preds[a_ok & ~b_ok],
    }
    similar = set(l for g in (groups or {}).values() for l in g)

    picked = []
    per_type = max(1, -(-n // len(pools)))          # ceiling division
    for case_type, pool in pools.items():
        if pool.empty:
            continue
        in_group = pool[pool["true_label"].isin(similar)] if similar else pool
        source = in_group if len(in_group) >= per_type else pool
        chosen = source.sample(min(per_type, len(source)), random_state=seed)
        picked.append(chosen.assign(case_type=case_type))
    cases = pd.concat(picked) if picked else preds.head(0)
    return cases[["case_type", "text", "true_label", a, b]].reset_index(drop=True)
