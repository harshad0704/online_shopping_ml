"""
End-to-end training pipeline for Online Shoppers Purchasing Intention Prediction.

Workflow (strictly leakage-free):
1. Load and verify UCI Online Shoppers dataset (12,330 rows, 17 features, 1 target).
2. Remove exact duplicates (125 rows) so identical rows never span train and test.
3. Perform stratified 80/20 train/test split (random_state=42). Test set stays untouched!
4. Evaluate traditional ML candidates via 5-fold Stratified CV inside training data:
   - Logistic Regression (Baseline, Class Weighted, SMOTE)
   - Random Forest (Class Weighted, SMOTE)
   - XGBoost (Class Weighted, SMOTE)
   Every CV fold fits preprocessing (and SMOTE, if enabled) ONLY on its training fold.
5. Select the best traditional ML model using CV F1-score (tie-break: CV ROC-AUC).
6. Refit traditional ML models on full training set and evaluate on untouched test set.
7. Train a compact 3-hidden-layer TensorFlow/Keras MLP using a validation split carved
   ONLY from the training set, with class weights and early stopping.
8. Save best traditional ML artifacts (Joblib), MLP artifacts (.keras + Joblib + JSON),
   evaluation figures (PNG), and outputs/metrics.json.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# TensorFlow reproducibility environment variables MUST be set before importing TensorFlow.
# Note: PYTHONHASHSEED=42 should also be set in the shell prior to starting Python
# (e.g. `$env:PYTHONHASHSEED="42"; python -m src.train`) for full hash determinism.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.evaluate import (
    compute_classification_metrics,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_mlp_training_history,
    plot_model_comparison,
    plot_roc_curves,
    select_best_model_name,
)
from src.preprocessing import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    build_preprocessor,
    encode_target,
    get_class_distribution,
    load_dataset,
    split_dataset,
)

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"

DEFAULT_THRESHOLD: float = 0.5
CV_FOLDS: int = 5
MLP_VAL_SIZE: float = 0.15


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """
    Fix random seeds across Python, NumPy, and TensorFlow/Keras and enable
    supported deterministic TensorFlow ops.

    For strictest reproducibility, set these environment variables BEFORE launching Python:
      - PYTHONHASHSEED=42
      - TF_ENABLE_ONEDNN_OPTS=0
      - TF_DETERMINISTIC_OPS=1
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def build_ml_candidates(scale_pos_weight: float) -> dict[str, dict[str, Any]]:
    """
    Build unfitted candidate pipelines for traditional ML comparison.

    Every pipeline embeds build_preprocessor() so cross_validate() fits imputers,
    scalers, encoders, and SMOTE strictly inside each training fold (no leakage).
    """
    return {
        "Logistic Regression (Baseline)": {
            "imbalance_strategy": "none",
            "uses_smote": False,
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        },
        "Logistic Regression (Class Weighted)": {
            "imbalance_strategy": "class_weight='balanced'",
            "uses_smote": False,
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        "Logistic Regression (SMOTE)": {
            "imbalance_strategy": "SMOTE (train fold only)",
            "uses_smote": True,
            "pipeline": ImbPipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        },
        "Random Forest (Class Weighted)": {
            "imbalance_strategy": "class_weight='balanced'",
            "uses_smote": False,
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=15,
                            min_samples_leaf=2,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
        "Random Forest (SMOTE)": {
            "imbalance_strategy": "SMOTE (train fold only)",
            "uses_smote": True,
            "pipeline": ImbPipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=15,
                            min_samples_leaf=2,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
        "XGBoost (Class Weighted)": {
            "imbalance_strategy": f"scale_pos_weight={scale_pos_weight:.2f}",
            "uses_smote": False,
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        XGBClassifier(
                            n_estimators=300,
                            learning_rate=0.05,
                            max_depth=5,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
        "XGBoost (SMOTE)": {
            "imbalance_strategy": "SMOTE (train fold only)",
            "uses_smote": True,
            "pipeline": ImbPipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    (
                        "classifier",
                        XGBClassifier(
                            n_estimators=300,
                            learning_rate=0.05,
                            max_depth=5,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            eval_metric="logloss",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
    }


def build_mlp_model(input_dim: int) -> keras.Model:
    """
    Build a compact 3-hidden-layer MLP for binary classification.

    Architecture:
      Input(input_dim) -> Dense(64, ReLU) -> BatchNorm -> Dropout(0.30)
                       -> Dense(32, ReLU) -> BatchNorm -> Dropout(0.25)
                       -> Dense(16, ReLU) -> Dropout(0.15)
                       -> Dense(1, Sigmoid)
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="session_features"),
            layers.Dense(64, activation="relu", name="hidden_1"),
            layers.BatchNormalization(name="bn_1"),
            layers.Dropout(0.30, name="dropout_1"),
            layers.Dense(32, activation="relu", name="hidden_2"),
            layers.BatchNormalization(name="bn_2"),
            layers.Dropout(0.25, name="dropout_2"),
            layers.Dense(16, activation="relu", name="hidden_3"),
            layers.Dropout(0.15, name="dropout_3"),
            layers.Dense(1, activation="sigmoid", name="purchase_probability"),
        ],
        name="online_shoppers_mlp",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def train_and_evaluate() -> dict[str, Any]:
    """Run the full training, evaluation, artifact-saving, and reporting pipeline."""
    set_global_seed(RANDOM_STATE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Online Shoppers Purchasing Intention - Training Pipeline (Milestone 1)")
    print("=" * 72)

    # 1. Load dataset and record raw stats
    raw_df = load_dataset(DATASET_PATH)
    raw_missing = int(raw_df.isna().sum().sum())
    raw_target = encode_target(raw_df[TARGET_COL])
    raw_class_dist = get_class_distribution(raw_target)

    print(f"Loaded dataset: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
    print(f"Missing values (raw): {raw_missing}")

    # 2. Deduplicate and split BEFORE fitting any preprocessing or SMOTE
    X_train, X_test, y_train, y_test, split_meta = split_dataset(
        raw_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        drop_duplicates=True,
    )
    dedup_class_dist = get_class_distribution(pd.concat([y_train, y_test]))
    train_class_dist = get_class_distribution(y_train)
    test_class_dist = get_class_distribution(y_test)

    print(
        f"Duplicates removed: {split_meta['duplicate_rows_found']} "
        f"(rows used: {split_meta['rows_used']})"
    )
    print(
        f"Stratified split -> Train: {len(X_train)} rows "
        f"({train_class_dist['true_pct']}% True), "
        f"Test: {len(X_test)} rows ({test_class_dist['true_pct']}% True)"
    )

    # Compute imbalance ratio strictly from training labels
    neg_train = train_class_dist["false_count"]
    pos_train = train_class_dist["true_count"]
    scale_pos_weight = neg_train / pos_train

    # 3. Cross-validate traditional ML candidates on training data ONLY
    candidates = build_ml_candidates(scale_pos_weight=scale_pos_weight)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1_score": "f1",
        "roc_auc": "roc_auc",
    }

    models_summary: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Any] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    confusion_matrices: dict[str, list[list[int]]] = {}

    print(f"\nRunning {CV_FOLDS}-fold Stratified CV on traditional ML models...")
    for name, spec in candidates.items():
        cv_scores = cross_validate(
            clone(spec["pipeline"]),
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        cv_metrics = {
            metric: round(float(np.mean(cv_scores[f"test_{metric}"])), 4)
            for metric in scoring
        }
        cv_std = {
            f"{metric}_std": round(float(np.std(cv_scores[f"test_{metric}"])), 4)
            for metric in scoring
        }

        # Refit on full training set (test set remains untouched)
        fitted = clone(spec["pipeline"])
        fitted.fit(X_train, y_train)
        fitted_pipelines[name] = fitted

        # Final unbiased evaluation on the untouched test set
        y_proba = fitted.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= DEFAULT_THRESHOLD).astype(int)
        test_metrics = compute_classification_metrics(y_test.to_numpy(), y_pred, y_proba)

        models_summary[name] = {
            "family": "Traditional ML",
            "imbalance_strategy": spec["imbalance_strategy"],
            "uses_smote": spec["uses_smote"],
            "cv_metrics": {**cv_metrics, **cv_std},
            "test_metrics": test_metrics,
        }
        test_probabilities[name] = y_proba
        confusion_matrices[name] = test_metrics["confusion_matrix"]

        print(
            f"  - {name:38s} | "
            f"CV F1={cv_metrics['f1_score']:.4f} AUC={cv_metrics['roc_auc']:.4f} | "
            f"Test F1={test_metrics['f1_score']:.4f} AUC={test_metrics['roc_auc']:.4f}"
        )

    # Select best traditional ML model using CV metrics ONLY (no peeking at test set!)
    best_ml_name = select_best_model_name(
        models_summary,
        metric_group="cv_metrics",
        primary_metric="f1_score",
        tiebreaker_metric="roc_auc",
    )
    print(f"\nBest traditional ML model (selected by {CV_FOLDS}-fold CV F1): {best_ml_name}")

    # 4. Feature importance for top tree-based models (RF and XGBoost)
    best_rf_name = select_best_model_name(
        {k: v for k, v in models_summary.items() if k.startswith("Random Forest")},
        metric_group="cv_metrics",
    )
    best_xgb_name = select_best_model_name(
        {k: v for k, v in models_summary.items() if k.startswith("XGBoost")},
        metric_group="cv_metrics",
    )

    rf_pipe = fitted_pipelines[best_rf_name]
    rf_feature_names = list(rf_pipe.named_steps["preprocessor"].get_feature_names_out())
    top_rf_features = plot_feature_importance(
        rf_feature_names,
        rf_pipe.named_steps["classifier"].feature_importances_,
        title=f"Top 15 Feature Importances — {best_rf_name}",
        output_path=FIGURES_DIR / "feature_importance_rf.png",
        top_n=15,
    )

    xgb_pipe = fitted_pipelines[best_xgb_name]
    xgb_feature_names = list(xgb_pipe.named_steps["preprocessor"].get_feature_names_out())
    top_xgb_features = plot_feature_importance(
        xgb_feature_names,
        xgb_pipe.named_steps["classifier"].feature_importances_,
        title=f"Top 15 Feature Importances — {best_xgb_name}",
        output_path=FIGURES_DIR / "feature_importance_xgb.png",
        top_n=15,
    )

    # 5. Deep Learning: Compact MLP (TensorFlow/Keras)
    print("\nTraining compact TensorFlow/Keras MLP...")
    # Carve validation set ONLY from X_train; test set stays completely untouched.
    X_mlp_train, X_mlp_val, y_mlp_train, y_mlp_val = train_test_split(
        X_train,
        y_train,
        test_size=MLP_VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    # Fit dedicated MLP preprocessor ONLY on X_mlp_train
    mlp_preprocessor = build_preprocessor()
    X_mlp_train_t = mlp_preprocessor.fit_transform(X_mlp_train).astype(np.float32)
    X_mlp_val_t = mlp_preprocessor.transform(X_mlp_val).astype(np.float32)
    X_test_mlp_t = mlp_preprocessor.transform(X_test).astype(np.float32)
    mlp_feature_names = list(mlp_preprocessor.get_feature_names_out())

    # Balanced class weights computed strictly from y_mlp_train
    classes = np.array([0, 1])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_mlp_train.to_numpy(),
    )
    mlp_class_weights = {0: float(weights[0]), 1: float(weights[1])}

    mlp_model = build_mlp_model(input_dim=X_mlp_train_t.shape[1])
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=10,
        restore_best_weights=True,
    )

    history = mlp_model.fit(
        X_mlp_train_t,
        y_mlp_train.to_numpy(),
        validation_data=(X_mlp_val_t, y_mlp_val.to_numpy()),
        epochs=60,
        batch_size=64,
        class_weight=mlp_class_weights,
        callbacks=[early_stopping],
        verbose=0,
    )

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_epoch = int(np.argmax(hist_dict["val_auc"])) + 1
    best_val_auc = float(max(hist_dict["val_auc"]))

    mlp_test_proba = mlp_model.predict(X_test_mlp_t, verbose=0).ravel()
    mlp_test_pred = (mlp_test_proba >= DEFAULT_THRESHOLD).astype(int)
    mlp_test_metrics = compute_classification_metrics(
        y_test.to_numpy(),
        mlp_test_pred,
        mlp_test_proba,
    )

    mlp_name = "MLP Neural Network (Keras)"
    models_summary[mlp_name] = {
        "family": "Deep Learning (TensorFlow/Keras)",
        "imbalance_strategy": (
            f"class_weight={{0: {mlp_class_weights[0]:.2f}, 1: {mlp_class_weights[1]:.2f}}}"
        ),
        "uses_smote": False,
        "validation_metrics": {
            "best_epoch": best_epoch,
            "epochs_trained": len(hist_dict["loss"]),
            "best_val_auc": round(best_val_auc, 4),
        },
        "test_metrics": mlp_test_metrics,
    }
    test_probabilities[mlp_name] = mlp_test_proba
    confusion_matrices[mlp_name] = mlp_test_metrics["confusion_matrix"]

    print(
        f"  - {mlp_name:38s} | "
        f"Best Epoch={best_epoch}/{len(hist_dict['loss'])} Val AUC={best_val_auc:.4f} | "
        f"Test F1={mlp_test_metrics['f1_score']:.4f} AUC={mlp_test_metrics['roc_auc']:.4f}"
    )

    plot_mlp_training_history(
        hist_dict,
        best_epoch=best_epoch,
        output_path=FIGURES_DIR / "mlp_training_history.png",
    )

    # 6. Overall comparison charts
    plot_model_comparison(
        models_summary,
        output_path=FIGURES_DIR / "model_comparison.png",
        metric_group="test_metrics",
    )
    plot_roc_curves(
        y_test.to_numpy(),
        test_probabilities,
        output_path=FIGURES_DIR / "roc_curves.png",
    )
    plot_confusion_matrices(
        confusion_matrices,
        output_path=FIGURES_DIR / "confusion_matrices.png",
    )

    # Identify best overall model on untouched test set (reported transparently)
    best_overall_name = select_best_model_name(
        models_summary,
        metric_group="test_metrics",
        primary_metric="f1_score",
        tiebreaker_metric="roc_auc",
    )

    # 7. Save model artifacts (clean inference-ready sklearn Pipeline + components)
    best_fitted_raw = fitted_pipelines[best_ml_name]
    best_preprocessor = best_fitted_raw.named_steps["preprocessor"]
    best_estimator = best_fitted_raw.named_steps["classifier"]
    best_feature_names = list(best_preprocessor.get_feature_names_out())

    # Wrap ONLY preprocessor + classifier so inference never contains a SMOTE step
    clean_inference_pipeline = Pipeline(
        steps=[
            ("preprocessor", best_preprocessor),
            ("classifier", best_estimator),
        ]
    )

    joblib.dump(clean_inference_pipeline, MODELS_DIR / "best_ml_pipeline.joblib")
    joblib.dump(best_preprocessor, MODELS_DIR / "best_ml_preprocessor.joblib")
    joblib.dump(best_estimator, MODELS_DIR / "best_ml_estimator.joblib")

    # Save Keras MLP in native .keras format + its fitted preprocessor & config
    mlp_model.save(MODELS_DIR / "mlp_model.keras")
    joblib.dump(mlp_preprocessor, MODELS_DIR / "mlp_preprocessor.joblib")

    # Collect valid category values from training set (useful for Milestone 2 FastAPI validation)
    category_values = {
        col: sorted(X_train[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    feature_metadata = {
        "best_traditional_ml_model": best_ml_name,
        "uses_smote_during_training": bool(candidates[best_ml_name]["uses_smote"]),
        "threshold": DEFAULT_THRESHOLD,
        "target_column": TARGET_COL,
        "raw_features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_values": category_values,
        "transformed_feature_count": len(best_feature_names),
        "transformed_feature_names": best_feature_names,
    }
    (MODELS_DIR / "feature_metadata.json").write_text(
        json.dumps(feature_metadata, indent=2),
        encoding="utf-8",
    )

    mlp_config = {
        "model_name": mlp_name,
        "model_file": "mlp_model.keras",
        "preprocessor_file": "mlp_preprocessor.joblib",
        "input_dim": int(X_mlp_train_t.shape[1]),
        "architecture": [
            {"layer": "Dense", "units": 64, "activation": "relu", "batch_norm": True, "dropout": 0.30},
            {"layer": "Dense", "units": 32, "activation": "relu", "batch_norm": True, "dropout": 0.25},
            {"layer": "Dense", "units": 16, "activation": "relu", "batch_norm": False, "dropout": 0.15},
            {"layer": "Dense", "units": 1, "activation": "sigmoid"},
        ],
        "optimizer": "Adam",
        "learning_rate": 1e-3,
        "loss": "binary_crossentropy",
        "batch_size": 64,
        "epochs_trained": len(hist_dict["loss"]),
        "best_epoch": best_epoch,
        "best_val_auc": round(best_val_auc, 4),
        "class_weights": {str(k): round(v, 4) for k, v in mlp_class_weights.items()},
        "threshold": DEFAULT_THRESHOLD,
        "random_state": RANDOM_STATE,
        "transformed_feature_names": mlp_feature_names,
    }
    (MODELS_DIR / "mlp_config.json").write_text(
        json.dumps(mlp_config, indent=2),
        encoding="utf-8",
    )

    # 8. Build and save outputs/metrics.json (single source of truth for Milestone 2)
    metrics_payload: dict[str, Any] = {
        "project": "Online Shoppers Purchasing Intention Prediction",
        "milestone": "Milestone 1 - ML Core",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_info": {
            "name": "UCI Online Shoppers Purchasing Intention Dataset",
            "uci_id": 468,
            "source_url": "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset",
            "file": "dataset/online_shoppers_intention.csv",
            "raw_rows": int(raw_df.shape[0]),
            "raw_columns": int(raw_df.shape[1]),
            "input_feature_count": len(ALL_FEATURES),
            "missing_values_raw": raw_missing,
            "duplicate_rows_found": split_meta["duplicate_rows_found"],
            "duplicates_dropped": split_meta["duplicates_dropped"],
            "rows_after_deduplication": split_meta["rows_used"],
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "target_column": TARGET_COL,
            "transformed_feature_count": len(best_feature_names),
        },
        "split_info": {
            "strategy": "Stratified train/test split (before fitting any preprocessing or resampling)",
            "test_size": TEST_SIZE,
            "mlp_validation_size_from_train": MLP_VAL_SIZE,
            "cv_folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
            "train_rows": split_meta["train_rows"],
            "test_rows": split_meta["test_rows"],
            "mlp_train_rows": int(len(X_mlp_train)),
            "mlp_val_rows": int(len(X_mlp_val)),
        },
        "class_distribution": {
            "raw": raw_class_dist,
            "deduplicated": dedup_class_dist,
            "train": train_class_dist,
            "test": test_class_dist,
        },
        "models": models_summary,
        "feature_importance_top15": {
            best_rf_name: top_rf_features,
            best_xgb_name: top_xgb_features,
        },
        "mlp_training_summary": {
            "epochs_trained": len(hist_dict["loss"]),
            "best_epoch": best_epoch,
            "best_val_auc": round(best_val_auc, 4),
            "final_train_loss": round(hist_dict["loss"][-1], 4),
            "final_val_loss": round(hist_dict["val_loss"][-1], 4),
            "class_weights": {str(k): round(v, 4) for k, v in mlp_class_weights.items()},
        },
        "best_traditional_ml_model": {
            "name": best_ml_name,
            "selection_criterion": f"{CV_FOLDS}-fold Stratified CV F1-score (tie-break: ROC-AUC)",
            "cv_f1_score": models_summary[best_ml_name]["cv_metrics"]["f1_score"],
            "cv_roc_auc": models_summary[best_ml_name]["cv_metrics"]["roc_auc"],
            "test_f1_score": models_summary[best_ml_name]["test_metrics"]["f1_score"],
            "test_roc_auc": models_summary[best_ml_name]["test_metrics"]["roc_auc"],
        },
        "best_overall_model": {
            "name": best_overall_name,
            "selection_criterion": "Untouched test set F1-score (tie-break: ROC-AUC)",
            "test_accuracy": models_summary[best_overall_name]["test_metrics"]["accuracy"],
            "test_precision": models_summary[best_overall_name]["test_metrics"]["precision"],
            "test_recall": models_summary[best_overall_name]["test_metrics"]["recall"],
            "test_f1_score": models_summary[best_overall_name]["test_metrics"]["f1_score"],
            "test_roc_auc": models_summary[best_overall_name]["test_metrics"]["roc_auc"],
        },
    }

    metrics_path = OUTPUTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"Best Traditional ML Model (CV): {best_ml_name}")
    print(f"Best Overall Model (Test F1):   {best_overall_name}")
    print(f"Saved metrics to:               {metrics_path}")
    print(f"Saved figures to:               {FIGURES_DIR}")
    print(f"Saved model artifacts to:       {MODELS_DIR}")
    print("=" * 72)

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
