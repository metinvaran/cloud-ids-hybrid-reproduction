"""Single-file Codespaces entry point for the hybrid cloud IDS experiment.

Run `python main.py` for the synthetic pipeline demo, or pass benchmark CSV files
and a target column. Demo results are not paper benchmark results.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline


def make_demo_csv(path: Path, seed: int = 42) -> None:
    """Create a small deterministic dataset only to demonstrate the code path."""
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=2400, n_features=18, n_informative=8, n_redundant=4,
        n_classes=4, n_clusters_per_class=1, weights=[.68, .16, .10, .06],
        class_sep=1.0, flip_y=.035, random_state=seed,
    )
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(X, columns=[f"flow_feature_{i:02d}" for i in range(X.shape[1])])
    frame["protocol"] = rng.choice(["tcp", "udp", "icmp"], len(y), p=[.68, .28, .04])
    frame["service"] = rng.choice(["web", "dns", "ssh", "other"], len(y))
    frame["label"] = np.asarray(["benign", "dos", "probe", "credential_attack"])[y]
    frame.to_csv(path, index=False)


def read_dataset(path: str, target: str, seed: int, max_rows: int | None = None):
    frame = pd.read_csv(path, low_memory=False)
    if max_rows and len(frame) > max_rows:
        frame = frame.sample(n=max_rows, random_state=seed)
    if target not in frame.columns:
        raise ValueError(f"Target {target!r} not found. Columns: {list(frame.columns)}")
    frame = frame.dropna(subset=[target]).copy()
    y = frame.pop(target).astype(str)
    drop = [c for c in frame if frame[c].nunique(dropna=False) <= 1]
    paired = {"label": "attack_cat", "attack_cat": "label", "class": "label"}.get(target.lower())
    if paired:
        drop.extend(c for c in frame if c.lower() == paired and c not in drop)
    ids = {"id", "flow_id", "flowid", "record_id", "row_id"}
    drop.extend(c for c in frame if c.lower() in ids and c not in drop)
    return frame.drop(columns=drop), y, drop


def make_preprocessor(X):
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())])
    category_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", category_pipe, categorical)],
        verbose_feature_names_out=False,
    )


def rank_features(X, y, names, count):
    mi = np.nan_to_num(mutual_info_classif(X, y, random_state=42))
    cs = np.nan_to_num(chi2(X, y)[0])
    rank = (pd.Series(mi).rank(ascending=False).to_numpy() +
            pd.Series(cs).rank(ascending=False).to_numpy()) / 2
    order = np.argsort(rank)
    table = pd.DataFrame({"feature": names, "mutual_information": mi,
                          "chi_square": cs, "combined_rank": rank}).sort_values("combined_rank")
    return order[:min(count, X.shape[1])], table


def binary_pso(X, y, candidate_idx, particles=8, iterations=8, seed=42):
    """Binary PSO wrapper; validation balanced accuracy is penalized slightly for large subsets."""
    rng = np.random.default_rng(seed)
    Xc = X[:, candidate_idx]
    X_fit, X_val, y_fit, y_val = train_test_split(Xc, y, test_size=.22, stratify=y, random_state=seed)
    dim = Xc.shape[1]
    pos = rng.integers(0, 2, size=(particles, dim)).astype(float)
    pos[:, 0] = 1
    vel = rng.normal(0, .5, size=pos.shape)
    personal, pscore = pos.copy(), np.full(particles, -np.inf)
    global_pos, global_score, trace = personal[0].copy(), -np.inf, []

    def fitness(mask):
        selected = np.flatnonzero(mask > .5)
        if not len(selected):
            return -np.inf
        clf = RandomForestClassifier(n_estimators=55, max_features="sqrt", n_jobs=-1,
                                     class_weight="balanced_subsample", random_state=seed)
        clf.fit(X_fit[:, selected], y_fit)
        return balanced_accuracy_score(y_val, clf.predict(X_val[:, selected])) - .015 * len(selected) / dim

    for _ in range(iterations):
        for i in range(particles):
            value = fitness(pos[i])
            if value > pscore[i]:
                pscore[i], personal[i] = value, pos[i].copy()
            if value > global_score:
                global_score, global_pos = value, pos[i].copy()
        trace.append(global_score)
        vel = .72 * vel + 1.35 * rng.random(pos.shape) * (personal - pos) + 1.35 * rng.random(pos.shape) * (global_pos - pos)
        prob = 1 / (1 + np.exp(-np.clip(vel, -8, 8)))
        pos = (rng.random(pos.shape) < prob).astype(float)
        pos[0] = global_pos
    selected = np.flatnonzero(global_pos > .5)
    if not len(selected):
        selected = np.array([0])
    return candidate_idx[selected], trace


def score_metrics(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
    }


def run(train_csv, target, output, test_csv=None, max_rows=None, seed=42,
        candidate_count=30, particles=8, iterations=8):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    X_train_raw, y_train_raw, dropped = read_dataset(train_csv, target, seed, max_rows)
    encoder = LabelEncoder()
    if test_csv:
        X_test_raw, y_test_raw, dropped_test = read_dataset(test_csv, target, seed, max_rows)
        dropped = sorted(set(dropped + dropped_test))
        X_test_raw = X_test_raw.reindex(columns=X_train_raw.columns)
        encoder.fit(pd.concat([y_train_raw, y_test_raw], ignore_index=True))
        y_train, y_test = encoder.transform(y_train_raw), encoder.transform(y_test_raw)
    else:
        y_all = encoder.fit_transform(y_train_raw)
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_train_raw, y_all, test_size=.25, stratify=y_all, random_state=seed)

    prep = make_preprocessor(X_train_raw)
    X_train, X_test = prep.fit_transform(X_train_raw), prep.transform(X_test_raw)
    names = prep.get_feature_names_out()
    baseline = RandomForestClassifier(n_estimators=180, max_features="sqrt", n_jobs=-1,
                                      class_weight="balanced_subsample", random_state=seed)
    baseline.fit(X_train, y_train)
    baseline_scores = score_metrics(y_test, baseline.predict(X_test))

    candidates, ranking = rank_features(X_train, y_train, names, candidate_count)
    selected, trace = binary_pso(X_train, y_train, candidates, particles, iterations, seed)
    class_counts = np.bincount(y_train)
    min_count = int(class_counts[class_counts > 0].min())
    if min_count < 2:
        raise ValueError("SMOTE needs at least two training rows in each class.")
    X_bal, y_bal = SMOTE(random_state=seed, k_neighbors=min(5, min_count - 1)).fit_resample(X_train[:, selected], y_train)
    model = RandomForestClassifier(n_estimators=220, max_features="sqrt", n_jobs=-1,
                                   class_weight="balanced_subsample", random_state=seed)
    started = time.perf_counter()
    model.fit(X_bal, y_bal)
    fit_seconds = time.perf_counter() - started
    pred = model.predict(X_test[:, selected])
    hybrid_scores = score_metrics(y_test, pred)
    classes = encoder.classes_.tolist()
    results = {
        "dataset": train_csv, "test_dataset": test_csv, "train_rows": len(X_train_raw),
        "test_rows": len(X_test_raw), "raw_features": X_train_raw.shape[1],
        "encoded_features": int(X_train.shape[1]), "candidate_features": len(candidates),
        "selected_features": len(selected), "classes": classes,
        "dropped_columns": dropped, "baseline_random_forest": baseline_scores,
        "hybrid_ig_chi2_pso_smote_rf": hybrid_scores, "fit_seconds": fit_seconds,
        "note": "Independent implementation of the reported workflow; scores depend on data preparation and are not claimed to equal the paper.",
    }
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    ranking.to_csv(output / "feature_ranking.csv", index=False)
    selected_names = names[selected]
    pd.DataFrame({"selected_feature": selected_names}).to_csv(output / "selected_features.csv", index=False)
    plot_metrics(baseline_scores, hybrid_scores, output / "metrics_comparison.png")
    plot_cm(y_test, pred, classes, output / "confusion_matrix.png")
    plot_importance(model, selected_names, output / "feature_importance.png")
    plot_trace(trace, output / "pso_fitness.png")
    print(f"Saved figures and metrics to {output.resolve()}")
    print(f"Hybrid macro-F1: {hybrid_scores['f1_macro']:.4f}")


def plot_metrics(base, hybrid, path):
    keys = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Balanced acc.", "Macro precision", "Macro recall", "Macro F1"]
    x, w = np.arange(len(keys)), .36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x-w/2, [base[k] for k in keys], w, label="RF baseline", color="#8da0cb")
    ax.bar(x+w/2, [hybrid[k] for k in keys], w, label="Hybrid model", color="#1b9e77")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_xticks(x, labels, rotation=12, ha="right")
    ax.set_title("Held-out test performance"); ax.grid(axis="y", alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def plot_cm(y, pred, classes, path):
    cm = confusion_matrix(y, pred, labels=np.arange(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=classes,
                yticklabels=classes, vmin=0, vmax=1, ax=ax)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title("Normalized confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def plot_importance(model, selected_names, path):
    importance = pd.DataFrame({"feature": selected_names, "importance": model.feature_importances_})
    importance = importance.sort_values("importance").tail(18)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(importance.feature, importance.importance, color="#d95f02")
    ax.set_xlabel("RF impurity importance"); ax.set_title("Selected feature importance")
    ax.grid(axis="x", alpha=.25); fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def plot_trace(trace, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(np.arange(1, len(trace)+1), trace, marker="o", color="#7570b3")
    ax.set_xlabel("PSO iteration"); ax.set_ylabel("Best validation fitness")
    ax.set_title("Binary PSO convergence"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Single-file hybrid cloud IDS experiment")
    parser.add_argument("--csv", help="Training CSV; omit for synthetic demo")
    parser.add_argument("--test-csv", help="Optional separate labeled test CSV")
    parser.add_argument("--target", default="attack_cat", help="Class label column")
    parser.add_argument("--output", default="outputs", help="Output directory")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional quick-run row limit")
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--candidate-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo", action="store_true", help="Run synthetic pipeline demo")
    args = parser.parse_args()
    if args.demo or not args.csv:
        demo_path = Path(args.output) / "synthetic_demo.csv"
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        make_demo_csv(demo_path, args.seed)
        run(str(demo_path), "label", args.output, max_rows=args.max_rows, seed=args.seed,
            candidate_count=args.candidate_count, particles=args.particles, iterations=args.iterations)
    else:
        run(args.csv, args.target, args.output, test_csv=args.test_csv, max_rows=args.max_rows,
            seed=args.seed, candidate_count=args.candidate_count,
            particles=args.particles, iterations=args.iterations)


if __name__ == "__main__":
    main()
