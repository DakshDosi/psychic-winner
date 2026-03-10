"""
evaluate.py
Compares rule_model and spacy_model predictions against ground truth.
Outputs:
  - Console accuracy table
  - results_table.csv  (for Excel / report)
  - confusion_matrix.png (category predictions)

Requirements:
    pip install matplotlib scikit-learn openpyxl
Run AFTER generating predictions:
    python rule_model.py expenses_dataset.csv
    python spacy_model.py expenses_dataset.csv
    python evaluate.py
"""

import json
import csv
import re
from collections import defaultdict

# ─── Load predictions ──────────────────────────────────────────────────────────

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

# ─── Accuracy helpers ──────────────────────────────────────────────────────────

def normalize_amount(s):
    """Strip non-numeric chars and return int string."""
    if s is None:
        return None
    s = str(s).replace(",", "").strip().lower()
    m = re.search(r"\d+", s)
    return m.group() if m else None


def amount_correct(pred, true):
    return normalize_amount(pred) == normalize_amount(true)


def date_correct(pred, true):
    """Loose match: both contain same weekday/keyword."""
    if pred is None or true is None:
        return False
    KEYWORDS = ["today", "yesterday", "monday", "tuesday", "wednesday",
                "thursday", "friday", "saturday", "sunday",
                "last week", "this week", "this month", "last month",
                "last weekend", "last monday", "last tuesday", "last thursday",
                "last friday", "last saturday"]
    pred_l, true_l = pred.lower(), true.lower()
    for kw in KEYWORDS:
        if kw in pred_l and kw in true_l:
            return True
    # dateparser output: compare YYYY-MM string (month match)
    m_pred = re.search(r"\d{4}-\d{2}", pred_l)
    m_true = re.search(r"\d{4}-\d{2}", true_l)
    if m_pred and m_true:
        return m_pred.group()[:7] == m_true.group()[:7]
    return False


def category_correct(pred, true):
    return str(pred).lower().strip() == str(true).lower().strip()


def compute_accuracy(predictions):
    amt_ok = date_ok = cat_ok = 0
    n = len(predictions)
    for p in predictions:
        if amount_correct(p.get("amount"), p.get("true_amount")):
            amt_ok += 1
        if date_correct(p.get("date"), p.get("true_date")):
            date_ok += 1
        if category_correct(p.get("category"), p.get("true_category")):
            cat_ok += 1
    return {
        "amount_accuracy":   round(amt_ok / n * 100, 1),
        "date_accuracy":     round(date_ok / n * 100, 1),
        "category_accuracy": round(cat_ok / n * 100, 1),
        "overall":           round((amt_ok + date_ok + cat_ok) / (3*n) * 100, 1),
        "n": n
    }

# ─── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion(predictions, model_name, out_path):
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
        import numpy as np

        labels = sorted(set(
            [p["true_category"] for p in predictions] +
            [p["category"] for p in predictions]
        ))
        y_true = [p["true_category"] for p in predictions]
        y_pred = [p["category"] for p in predictions]

        cm = confusion_matrix(y_true, y_pred, labels=labels)
        fig, ax = plt.subplots(figsize=(10, 8))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
        ax.set_title(f"Category Confusion Matrix — {model_name}")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[evaluate] Confusion matrix saved → {out_path}")
    except ImportError:
        print("[evaluate] matplotlib/sklearn not installed — skipping confusion matrix plot")

# ─── Failure Case Analysis ─────────────────────────────────────────────────────

def find_failures(predictions, model_name, max_cases=6):
    failures = []
    for p in predictions:
        reasons = []
        if not amount_correct(p.get("amount"), p.get("true_amount")):
            reasons.append(f"Amount: predicted={p.get('amount')}, true={p.get('true_amount')}")
        if not date_correct(p.get("date"), p.get("true_date")):
            reasons.append(f"Date: predicted={p.get('date')}, true={p.get('true_date')}")
        if not category_correct(p.get("category"), p.get("true_category")):
            reasons.append(f"Category: predicted={p.get('category')}, true={p.get('true_category')}")
        if reasons:
            failures.append({"model": model_name, "text": p["text"], "errors": reasons})
        if len(failures) >= max_cases:
            break
    return failures

# ─── Save Results CSV ──────────────────────────────────────────────────────────

def save_results_csv(rule_acc, spacy_acc, out_path):
    rows = [
        ["Metric",            "Rule-Based Model", "spaCy Baseline"],
        ["Amount Accuracy (%)",   rule_acc["amount_accuracy"],   spacy_acc["amount_accuracy"]],
        ["Date Accuracy (%)",     rule_acc["date_accuracy"],     spacy_acc["date_accuracy"]],
        ["Category Accuracy (%)", rule_acc["category_accuracy"], spacy_acc["category_accuracy"]],
        ["Overall Accuracy (%)",  rule_acc["overall"],           spacy_acc["overall"]],
        ["Test Samples",          rule_acc["n"],                 spacy_acc["n"]],
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    print(f"[evaluate] Results table saved → {out_path}")

# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  NLP Expense Extractor — Evaluation Report")
    print("=" * 55)

    try:
        rule_preds  = load("rule_predictions_test.json")
        spacy_preds = load("spacy_predictions_test.json")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Run rule_model.py and spacy_model.py first.")
        raise SystemExit(1)

    rule_acc  = compute_accuracy(rule_preds)
    spacy_acc = compute_accuracy(spacy_preds)

    # Print table
    print(f"\n{'Metric':<28} {'Rule-Based':>12} {'spaCy':>12}")
    print("-" * 54)
    for key, label in [
        ("amount_accuracy",   "Amount Accuracy (%)"),
        ("date_accuracy",     "Date Accuracy (%)"),
        ("category_accuracy", "Category Accuracy (%)"),
        ("overall",           "Overall Accuracy (%)"),
    ]:
        print(f"{label:<28} {rule_acc[key]:>12} {spacy_acc[key]:>12}")
    print(f"{'Test Samples':<28} {rule_acc['n']:>12} {spacy_acc['n']:>12}")

    # Save CSV
    save_results_csv(rule_acc, spacy_acc, "results_table.csv")

    # Confusion matrices
    plot_confusion(rule_preds,  "Rule-Based", "confusion_rule.png")
    plot_confusion(spacy_preds, "spaCy",      "confusion_spacy.png")

    # Failure cases
    print("\n── Failure Cases (Rule-Based) ───────────────────────")
    for fc in find_failures(rule_preds, "Rule-Based"):
        print(f"  Text : {fc['text']}")
        for e in fc["errors"]:
            print(f"  └─ {e}")
        print()

    print("── Failure Cases (spaCy) ────────────────────────────")
    for fc in find_failures(spacy_preds, "spaCy"):
        print(f"  Text : {fc['text']}")
        for e in fc["errors"]:
            print(f"  └─ {e}")
        print()
