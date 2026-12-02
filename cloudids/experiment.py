"""Paper-inspired hybrid feature-selection cloud IDS experiment."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler, LabelEncoder


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def load_frame(csv_path: str, target: str, max_rows: int | None = None, seed: int = 42):
    frame = pd.read_csv(csv_path, low_memory=False)
    if max_rows and len(frame) > max_rows:
        frame = frame.sample(n=max_rows, random_state=seed)
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} not found. Available columns: {list(frame.columns)}")
    frame = frame.dropna(subset=[target]).copy()
    y = frame.pop(target).astype(str)
    # UNSW-NB15 carries a string attack_cat and numeric label. The caller chooses one.
    # Remove fully constant and likely row-index columns to avoid trivial leakage.
    drop = [c for c in frame if frame[c].nunique(dropna=False) <= 1]
    # Prevent common benchmark shortcuts: a companion label field or row key can
    # reveal the target without learning traffic behavior.
    target_lower = target.lower()
    leakage_pairs = {"label": "attack_cat", "attack_cat": "label", "class": "label"}
    paired = leakage_pairs.get(target_lower)
    if paired:
        drop.extend(c for c in frame.columns if c.lower() == paired and c not in drop)
    identifier_names = {"id", "flow_id", "flowid", "record_id", "row_id"}
    drop.extend(c for c in frame.columns if c.lower() in identifier_names and c not in drop)
    frame = frame.drop(columns=drop)
    if frame.empty:
        raise ValueError("No usable predictor columns remain after removing constants.")
    return frame, y, drop


def _build_preprocessor(X: pd.DataFrame):
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    numeric_pipe = ImbPipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())])
    categorical_pipe = ImbPipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    transformer = ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return transformer


def _rank_features(X_train, y_train, names: np.ndarray, candidate_count: int):
    """Combine mutual information and chi-square ranks; all transforms are train-only."""
    mi = mutual_info_classif(X_train, y_train, random_state=42)
    chi_scores, _ = chi2(X_train, y_train)
    mi = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)
    chi_scores = np.nan_to_num(chi_scores, nan=0.0, posinf=0.0, neginf=0.0)
    mi_rank = pd.Series(mi).rank(ascending=False, method="average").to_numpy()
    chi_rank = pd.Series(chi_scores).rank(ascending=False, method="average").to_numpy()
    combined = (mi_rank + chi_rank) / 2.0
    order = np.argsort(combined)
    n_candidates = min(candidate_count, X_train.shape[1])
    return order[:n_candidates], pd.DataFrame({
        "feature": names,
        "mutual_information": mi,
        "chi_square": chi_scores,
        "combined_rank": combined,
    }).sort_values("combined_rank")


def _binary_pso_select(X, y, candidate_idx, n_particles=8, n_iter=8, seed=42):
    """Compact binary PSO wrapper using validation balanced accuracy and a sparsity penalty."""
    from sklearn.metrics import balanced_accuracy_score

    rng = np.random.default_rng(seed)
    Xc = X[:, candidate_idx]
    X_fit, X_val, y_fit, y_val = train_test_split(
        Xc, y, test_size=0.22, stratify=y, random_state=seed
    )
    dimensions = Xc.shape[1]
    position = rng.integers(0, 2, size=(n_particles, dimensions)).astype(float)
    position[:, 0] = 1.0
    velocity = rng.normal(0, 0.5, size=position.shape)
    personal = position.copy()
    personal_scores = np.full(n_particles, -np.inf)
    global_position = personal[0].copy()
    global_score = -np.inf
    best_trace = []

    def score(mask):
        chosen = np.flatnonzero(mask > 0.5)
        if not len(chosen):
            return -np.inf
        clf = RandomForestClassifier(n_estimators=55, max_features="sqrt", n_jobs=-1,
                                     class_weight="balanced_subsample", random_state=seed)
        clf.fit(X_fit[:, chosen], y_fit)
        pred = clf.predict(X_val[:, chosen])
        bal = balanced_accuracy_score(y_val, pred)
        return float(bal - 0.015 * (len(chosen) / dimensions))

    for _ in range(n_iter):
        for i in range(n_particles):
            current = score(position[i])
            if current > personal_scores[i]:
                personal_scores[i] = current
                personal[i] = position[i].copy()
            if current > global_score:
                global_score = current
                global_position = position[i].copy()
        best_trace.append(global_score)
        r1 = rng.random(position.shape)
        r2 = rng.random(position.shape)
        velocity = 0.72 * velocity + 1.35 * r1 * (personal - position) + 1.35 * r2 * (global_position - position)
        probability = 1.0 / (1.0 + np.exp(-np.clip(velocity, -8, 8)))
        position = (rng.random(position.shape) < probability).astype(float)
        # Keep the global-best position in the swarm so progress is monotonic.
        position[0] = global_position
    chosen = np.flatnonzero(global_position > 0.5)
    if not len(chosen):
        chosen = np.array([int(np.argmax(np.mean(personal, axis=0)))])
    return candidate_idx[chosen], best_trace


def _metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def run_experiment(csv_path: str, target: str, output_dir: str = "outputs", max_rows: int | None = None,
                   seed: int = 42, candidate_count: int = 30, particles: int = 8, iterations: int = 8,
                   test_csv: str | None = None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X_train_raw, y_train_raw, dropped = load_frame(csv_path, target, max_rows=max_rows, seed=seed)
    label_encoder = LabelEncoder()
    if test_csv:
        X_test_raw, y_test_raw, dropped_test = load_frame(test_csv, target, max_rows=max_rows, seed=seed)
        dropped = sorted(set(dropped + dropped_test))
        # Use the training schema. Missing test columns are imputed; extra test
        # columns are ignored, preventing accidental train/test schema drift.
        X_test_raw = X_test_raw.reindex(columns=X_train_raw.columns)
        label_encoder.fit(pd.concat([y_train_raw, y_test_raw], ignore_index=True))
        y_train = label_encoder.transform(y_train_raw)
        y_test = label_encoder.transform(y_test_raw)
        rows_used = len(X_train_raw) + len(X_test_raw)
    else:
        y_all = label_encoder.fit_transform(y_train_raw)
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_train_raw, y_all, test_size=0.25, random_state=seed, stratify=y_all
        )
        rows_used = len(y_train_raw)
    preprocessor = _build_preprocessor(X_train_raw)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = preprocessor.get_feature_names_out()

    # Baseline: RF on all transformed features; no resampling or feature selection.
    baseline = RandomForestClassifier(n_estimators=180, max_features="sqrt", n_jobs=-1,
                                      class_weight="balanced_subsample", random_state=seed)
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_metrics = _metrics(y_test, baseline_pred)

    candidate_idx, ranking = _rank_features(X_train, y_train, feature_names, candidate_count)
    selected_idx, pso_trace = _binary_pso_select(
        X_train, y_train, candidate_idx, n_particles=particles, n_iter=iterations, seed=seed
    )
    # Resample only the training partition. Keep k_neighbors valid for small datasets.
    class_counts = np.bincount(y_train)
    smallest_class = int(class_counts[class_counts > 0].min())
    if smallest_class < 2:
        raise ValueError("SMOTE needs at least two training rows in every class; provide more data or reduce max_rows.")
    smote = SMOTE(random_state=seed, k_neighbors=min(5, smallest_class - 1))
    X_resampled, y_resampled = smote.fit_resample(X_train[:, selected_idx], y_train)
    hybrid = RandomForestClassifier(n_estimators=220, max_features="sqrt", n_jobs=-1,
                                     class_weight="balanced_subsample", random_state=seed)
    start = time.perf_counter()
    hybrid.fit(X_resampled, y_resampled)
    fit_seconds = time.perf_counter() - start
    hybrid_pred = hybrid.predict(X_test[:, selected_idx])
    hybrid_metrics = _metrics(y_test, hybrid_pred)
    classes = label_encoder.classes_.tolist()

    metrics = {
        "source_note": "Reproduction-style implementation of the paper's reported IG + Chi-square + PSO + SMOTE + Random Forest workflow. Results depend on the supplied dataset and split; they are not claimed to match the paper's exact numbers.",
        "dataset": str(csv_path),
        "rows_used": rows_used,
        "training_rows": len(X_train_raw),
        "test_rows": len(X_test_raw),
        "raw_features": X_train_raw.shape[1],
        "encoded_features": int(X_train.shape[1]),
        "candidate_features": len(candidate_idx),
        "selected_features": len(selected_idx),
        "classes": classes,
        "dropped_constant_columns": dropped,
        "baseline_random_forest": baseline_metrics,
        "hybrid_ig_chi2_pso_smote_rf": hybrid_metrics,
        "hybrid_fit_seconds": fit_seconds,
        "classification_report": classification_report(y_test, hybrid_pred, target_names=classes, output_dict=True, zero_division=0),
    }
    (out / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2), encoding="utf-8")
    ranking.to_csv(out / "feature_ranking.csv", index=False)
    selected_names = feature_names[selected_idx]
    pd.DataFrame({"selected_feature": selected_names}).to_csv(out / "selected_features.csv", index=False)

    _plot_metrics(baseline_metrics, hybrid_metrics, out / "metrics_comparison.png")
    _plot_confusion(y_test, hybrid_pred, classes, out / "confusion_matrix.png")
    _plot_features(ranking, hybrid, selected_names, out / "feature_importance.png")
    _plot_pso(pso_trace, out / "pso_fitness.png")
    model_bundle = {"preprocessor": preprocessor, "label_encoder": label_encoder, "model": hybrid,
                    "selected_indices": selected_idx, "selected_feature_names": selected_names}
    joblib.dump(model_bundle, out / "hybrid_cloud_ids.joblib")
    return metrics


def _plot_metrics(baseline, hybrid, path: Path):
    metrics = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Balanced accuracy", "Macro precision", "Macro recall", "Macro F1"]
    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width/2, [baseline[m] for m in metrics], width, label="RF baseline", color="#8da0cb")
    ax.bar(x + width/2, [hybrid[m] for m in metrics], width, label="Hybrid IG + χ² + PSO + SMOTE + RF", color="#1b9e77")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_xticks(x, labels, rotation=12, ha="right")
    ax.set_title("Test-set performance comparison"); ax.grid(axis="y", alpha=.25); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def _plot_confusion(y_true, y_pred, classes, path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title("Row-normalized confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right"); fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def _plot_features(ranking, model, selected_names, path: Path):
    imp = pd.DataFrame({"feature": selected_names, "importance": model.feature_importances_})
    imp = imp.sort_values("importance", ascending=True).tail(18)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(imp.feature, imp.importance, color="#d95f02")
    ax.set_xlabel("Random Forest impurity importance"); ax.set_title("Selected feature importance (top 18)")
    ax.grid(axis="x", alpha=.25); fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def _plot_pso(trace, path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(np.arange(1, len(trace) + 1), trace, marker="o", color="#7570b3")
    ax.set_xlabel("PSO iteration"); ax.set_ylabel("Best validation fitness")
    ax.set_title("Binary PSO feature-selection convergence"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)
