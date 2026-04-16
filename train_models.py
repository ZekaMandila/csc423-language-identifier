"""
CSC423 NLP Term Project
Language Identification System
Languages: English, Swahili, Sheng, Luhya
"""

import pandas as pd
import numpy as np
import re
import string
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ─────────────────────────────────────────────
# STEP 3: Data Preprocessing
# ─────────────────────────────────────────────

def preprocess_text(text):
    """
    Apply NLP preprocessing pipeline:
    1. Lowercase
    2. Remove punctuation
    3. Remove extra whitespace
    4. Basic tokenization (split on whitespace)
    5. Handle Sheng slang normalization
    """
    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Sheng slang normalization dictionary
    sheng_normalizer = {
        'maze': 'manze',
        'buda': 'buddy',
        'poa': 'cool',
        'tao': 'nairobi',
        'base': 'home',
        'msee': 'person',
        'fala': 'foolish',
        'chapaa': 'money',
        'dame': 'girl',
        'wasee': 'people',
        'float': 'lend',
        'kakitu': 'thing',
        'kanjo': 'nairobi city council',
    }
    tokens = text.split()
    tokens = [sheng_normalizer.get(t, t) for t in tokens]

    # Remove extra whitespace
    text = ' '.join(tokens).strip()
    return text


# ─────────────────────────────────────────────
# STEP 4 & 5: Feature Extraction + Model Training
# ─────────────────────────────────────────────

def build_pipeline(model, use_char_ngrams=True):
    """Build a sklearn Pipeline with TF-IDF + model."""
    if use_char_ngrams:
        vectorizer = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 4),
            max_features=5000,
            sublinear_tf=True
        )
    else:
        vectorizer = TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )
    return Pipeline([
        ('tfidf', vectorizer),
        ('clf', model)
    ])


def evaluate_model(name, pipeline, X_test, y_test, labels):
    """Compute and return evaluation metrics."""
    y_pred = pipeline.predict(X_test)
    return {
        'name': name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred, labels=labels),
        'report': classification_report(y_test, y_pred, target_names=labels, zero_division=0),
        'y_pred': y_pred
    }


def plot_confusion_matrix(cm, labels, title, output_path):
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=labels, yticklabels=labels, ax=ax
    )
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_model_comparison(results, output_path):
    """Bar chart comparing all models across metrics."""
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    model_names = [r['name'] for r in results]
    x = np.arange(len(metrics))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']

    for i, (result, color) in enumerate(zip(results, colors)):
        vals = [result[m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=result['name'], color=color, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison: Accuracy, Precision, Recall, F1-Score', fontsize=13, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([m.capitalize() for m in metrics], fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_language_distribution(df, output_path):
    """Bar chart of language sample counts."""
    counts = df['language'].value_counts()
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=colors[:len(counts)], alpha=0.85)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(v), ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_title('Dataset: Sample Count per Language', fontsize=13, fontweight='bold')
    ax.set_xlabel('Language', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    print("=" * 55)
    print("  CSC423 – Language Identification System")
    print("=" * 55)

    # ── Load Data ──────────────────────────────
    print("\n[1/6] Loading dataset...")
    df = pd.read_csv('data/dataset.csv')
    df['text'] = df['text'].astype(str).str.strip('"')
    print(f"      Total samples: {len(df)}")
    print(f"      Distribution:\n{df['language'].value_counts().to_string()}")

    # ── Preprocessing ──────────────────────────
    print("\n[2/6] Preprocessing text...")
    df['processed'] = df['text'].apply(preprocess_text)

    # ── Save processed dataset ─────────────────
    df.to_csv('data/processed_dataset.csv', index=False)
    print("      Saved: data/processed_dataset.csv")

    # ── Dataset distribution plot ──────────────
    plot_language_distribution(df, 'plots/language_distribution.png')
    print("      Saved: plots/language_distribution.png")

    # ── Train/Test Split ───────────────────────
    print("\n[3/6] Splitting data (80% train / 20% test)...")
    X = df['processed']
    y = df['language']
    labels = sorted(y.unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Define Models ──────────────────────────
    print("\n[4/6] Training models...")
    models = [
        ('Naive Bayes',         MultinomialNB(alpha=0.5)),
        ('Logistic Regression', LogisticRegression(max_iter=1000, C=5, random_state=42)),
        ('SVM (LinearSVC)',     LinearSVC(max_iter=2000, C=1.0, random_state=42)),
        ('Decision Tree',       DecisionTreeClassifier(max_depth=15, random_state=42)),
    ]

    results = []
    for name, clf in models:
        pipeline = build_pipeline(clf, use_char_ngrams=True)
        pipeline.fit(X_train, y_train)
        result = evaluate_model(name, pipeline, X_test, y_test, labels)
        results.append(result)
        joblib.dump(pipeline, f'models/{name.replace(" ", "_").replace("(", "").replace(")", "")}.pkl')
        print(f"      ✓ {name:25s}  Accuracy: {result['accuracy']:.4f}  F1: {result['f1']:.4f}")

    # ── Save best model separately ─────────────
    best = max(results, key=lambda r: r['f1'])
    best_idx = results.index(best)
    best_pipeline = build_pipeline(models[best_idx][1], use_char_ngrams=True)
    best_pipeline.fit(X_train, y_train)
    joblib.dump(best_pipeline, 'models/best_model.pkl')
    joblib.dump(labels, 'models/labels.pkl')
    print(f"\n      Best model: {best['name']}  →  saved as best_model.pkl")

    # ── Evaluation Plots ───────────────────────
    print("\n[5/6] Generating evaluation plots...")
    for result in results:
        safe_name = result['name'].replace(' ', '_').replace('(', '').replace(')', '')
        plot_confusion_matrix(
            result['confusion_matrix'], labels,
            f"Confusion Matrix – {result['name']}",
            f"plots/cm_{safe_name}.png"
        )
    plot_model_comparison(results, 'plots/model_comparison.png')
    print("      Confusion matrices & comparison chart saved to plots/")

    # ── Print Classification Reports ──────────
    print("\n[6/6] Classification Reports:")
    print("-" * 55)
    for r in results:
        print(f"\n{'='*20} {r['name']} {'='*20}")
        print(r['report'])

    # ── Summary Table ──────────────────────────
    print("\n" + "=" * 55)
    print(f"{'Model':<25} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}")
    print("-" * 55)
    for r in results:
        print(f"{r['name']:<25} {r['accuracy']:>6.4f} {r['precision']:>6.4f} {r['recall']:>6.4f} {r['f1']:>6.4f}")
    print("=" * 55)
    print(f"\n✔ Best model: {best['name']}  (F1 = {best['f1']:.4f})")
    print("✔ All models and plots saved successfully.\n")

    # ── Save metrics JSON ──────────────────────
    summary = [
        {k: (v.tolist() if isinstance(v, np.ndarray) else v)
         for k, v in r.items() if k not in ('confusion_matrix', 'report', 'y_pred')}
        for r in results
    ]
    with open('models/metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)

    return results, labels


if __name__ == '__main__':
    main()
