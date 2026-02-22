"""
utils.py - Helper functions for loading data, splitting, and evaluation.
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

def load_data(n_labeled, test_size=0.3, random_state=42):
    """
    load the data and split it up for training.
    downloads the digits dataset on the first run and saves everything to disk,
    then just loads from disk after that. returns a dict with all the splits.
    """
    labeled_path = os.path.join(PROCESSED_DIR, "labeled.csv")
    unlabeled_path = os.path.join(PROCESSED_DIR, "unlabeled.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    
    # if splits already exist, just load them
    if all(os.path.exists(p) for p in [labeled_path, unlabeled_path, test_path]):
        df_labeled = pd.read_csv(labeled_path)
        df_unlabeled = pd.read_csv(unlabeled_path)
        df_test = pd.read_csv(test_path)
        
        splits = {
            "X_labeled": df_labeled.drop("label", axis=1).values,
            "y_labeled": df_labeled["label"].values,
            "X_unlabeled": df_unlabeled.drop("label", axis=1).values,
            "y_unlabeled_true": df_unlabeled["label"].values,
            "X_test": df_test.drop("label", axis=1).values,
            "y_test": df_test["label"].values,
        }
        print(f"[DATA] Loaded splits from {PROCESSED_DIR}")
        print(f"[DATA] Labeled: {len(splits['y_labeled'])} | "
              f"Unlabeled: {len(splits['y_unlabeled_true'])} | "
              f"Test: {len(splits['y_test'])}")
        return splits
    
    # first time: download raw data
    csv_path = os.path.join(RAW_DIR, "digits.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        X = df.drop("label", axis=1).values
        y = df["label"].values
    else:
        os.makedirs(RAW_DIR, exist_ok=True)
        digits = load_digits()
        X, y = digits.data, digits.target
        cols = [f"pixel_{i}" for i in range(X.shape[1])]
        df = pd.DataFrame(X, columns=cols)
        df["label"] = y
        df.to_csv(csv_path, index=False)
        print(f"[DATA] Downloaded raw data to {csv_path}")
    
    print(f"[DATA] {X.shape[0]} samples, {X.shape[1]} features, "
          f"{len(np.unique(y))} classes")
    
    # create splits
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # stratified labeled selection
    rng = np.random.RandomState(random_state)
    classes = np.unique(y_train)
    per_class = max(1, n_labeled // len(classes))
    
    labeled_idx = []
    for c in classes:
        idx = np.where(y_train == c)[0]
        picked = rng.choice(idx, size=min(per_class, len(idx)), replace=False)
        labeled_idx.extend(picked.tolist())
    
    remaining = n_labeled - len(labeled_idx)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(len(y_train)), labeled_idx)
        extra = rng.choice(pool, size=remaining, replace=False)
        labeled_idx.extend(extra.tolist())
    
    labeled_idx = np.array(labeled_idx[:n_labeled])
    unlabeled_idx = np.setdiff1d(np.arange(len(y_train)), labeled_idx)
    
    splits = {
        "X_labeled": X_train[labeled_idx],
        "y_labeled": y_train[labeled_idx],
        "X_unlabeled": X_train[unlabeled_idx],
        "y_unlabeled_true": y_train[unlabeled_idx],
        "X_test": X_test,
        "y_test": y_test,
    }
    
    # save each split
    cols = [f"pixel_{i}" for i in range(X.shape[1])]
    
    df_l = pd.DataFrame(splits["X_labeled"], columns=cols)
    df_l["label"] = splits["y_labeled"]
    df_l.to_csv(labeled_path, index=False)
    
    df_u = pd.DataFrame(splits["X_unlabeled"], columns=cols)
    df_u["label"] = splits["y_unlabeled_true"]
    df_u.to_csv(unlabeled_path, index=False)
    
    df_t = pd.DataFrame(splits["X_test"], columns=cols)
    df_t["label"] = splits["y_test"]
    df_t.to_csv(test_path, index=False)
    
    print(f"[DATA] Created and saved splits to {PROCESSED_DIR}")
    print(f"[DATA] Labeled: {len(splits['y_labeled'])} | "
          f"Unlabeled: {len(splits['y_unlabeled_true'])} | "
          f"Test: {len(splits['y_test'])}")
    return splits


def evaluate_model(model, X_test, y_test, name="Model"):
    """
    test how good the model is and print the scores nicely.
    calculates and shows accuracy, precision, recall, and F1 score.
    """
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print("\n ", "-"*72)
    print(f"  {name}")
    print(" ", "-"*72)
    print(f"  Accuracy: {acc*100:.2f}%  |  Precision: {prec*100:.2f}%  |  "
          f"Recall: {rec*100:.2f}%  |  F1: {f1*100:.2f}%")
    print(" ", "-"*72)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def print_comparison_table(results, descriptions=None):
    """
    print a nice table that compares how different models did.
    shows accuracy, precision, recall and F1 for each model.
    if theres 2 models, also shows the difference between them.
    """
    rows = []
    for name, metrics in results.items():
        rows.append((
            name,
            metrics["accuracy"] * 100,
            metrics["precision"] * 100,
            metrics["recall"] * 100,
            metrics["f1"] * 100,
        ))
    
    # RF first, SSRF second
    rows.sort(key=lambda x: x[1])
    
    # compute gain row
    if len(rows) == 2:
        gain = (
            "Gain (SSRF - RF)",
            rows[1][1] - rows[0][1],
            rows[1][2] - rows[0][2],
            rows[1][3] - rows[0][3],
            rows[1][4] - rows[0][4],
        )
    
    w = 74
    print(f"\n  {'='*w}")
    print(f"  {'COMPARISON TABLE (all values in %)':^{w}}")
    if descriptions:
        print(f"  {'-'*w}")
        for desc in descriptions:
            print(f"  {desc}")
    print(f"  {'-'*w}")
    print(f"  {'Method':<28} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print(f"  {'-'*w}")
    for name, acc, prec, rec, f1 in rows:
        print(f"  {name:<28} {acc:>10.2f} {prec:>10.2f} {rec:>10.2f} {f1:>10.2f}")
    if len(rows) == 2:
        print(f"  {'-'*w}")
        name, acc, prec, rec, f1 = gain
        print(f"  {name:<28} {acc:>+10.2f} {prec:>+10.2f} {rec:>+10.2f} {f1:>+10.2f}")
    print(f"  {'='*w}\n")



