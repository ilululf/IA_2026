#!/usr/bin/env python3
"""
MODELO 3 DE LA CASCADA: TYPE II vs TYPE IV.

Objetivo:
    Clasificar únicamente los SRB que llegan a la tercera etapa de la cascada:
        0 = TYPE_II
        1 = TYPE_IV  (clase positiva)

Dataset por defecto:
    /home/igonzalez/ecallisto/dataset_images_656_top6_pchip_gapfill_meanfreq_positive_50_870

El script NO crea un dataset nuevo. Lee labels.csv del dataset original y filtra
únicamente las filas II e IV con imagen y máscara válidas.

Diseño del primer experimento:
- Usa todas las imágenes válidas II e IV del dataset original.
- Split reproducible train/validation/test estratificado por clase + estación.
- Sampling de train 50% TYPE_II / 50% TYPE_IV por defecto.
- Validation y test conservan su distribución física y NO usan augmentation.
- VGG16 ImageNet completamente congelada por defecto.
- Cabeza "thesis": AveragePooling2D(3x3) -> Flatten -> Dense -> Dropout -> Sigmoid.
- Grid search de batch size, learning rate y dense units.
- Métricas: accuracy, balanced accuracy, macro-F1, ROC-AUC, precision/recall/F1
  por clase, FNR y FPR de TYPE_IV.
- Exporta predicciones de validation/test, matrices de confusión y breakdown por
  estación.

IMPORTANTE:
Este archivo reutiliza utilidades del script del Modelo 2. Debe guardarse en la
misma carpeta que:
    train_vgg16_gridsearch_model2_typeIII_vs_other_v1.py

Ruta recomendada:
    /home/igonzalez/ecallisto/ecallisto-srb-ai/scripts/training/
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
from tqdm import tqdm


# ============================================================
# IMPORTAR UTILIDADES YA PROBADAS DEL MODELO 2
# ============================================================

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import train_vgg16_gridsearch_model2_typeIII_vs_other_v1 as base


# ============================================================
# CONFIGURACIÓN DEL MODELO 3
# ============================================================

DEFAULT_DATASET_ROOT = Path(
    "/home/igonzalez/ecallisto/dataset_images_656_top6_pchip_gapfill_meanfreq_positive_50_870"
)

DEFAULT_RUNS_ROOT = Path(
    "/home/igonzalez/ecallisto/ecallisto-srb-ai/training_runs"
)

CLASS_NAMES = ["TYPE_II", "TYPE_IV"]
ORIGINAL_LABELS = ["II", "IV"]
CLASS_TO_ID = {"II": 0, "IV": 1}
ID_TO_CLASS = {0: "TYPE_II", 1: "TYPE_IV"}
POSITIVE_CLASS = "TYPE_IV"
SEED = 7
AUTOTUNE = tf.data.AUTOTUNE

# Se actualizan también los globals usados por load_labels_dataframe() del
# Modelo 2 para que filtre únicamente II e IV y cree label_id correctamente.
base.CLASS_NAMES = CLASS_NAMES
base.ORIGINAL_LABELS = ORIGINAL_LABELS
base.CLASS_TO_ID = CLASS_TO_ID
base.ID_TO_CLASS = ID_TO_CLASS


# ============================================================
# UTILIDADES LOCALES
# ============================================================

def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_confusion_matrix_csv(cm: np.ndarray, path: Path) -> None:
    df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    df.index.name = "actual"
    df.columns.name = "predicted"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, encoding="utf-8")


def save_confusion_matrix_png(cm: np.ndarray, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(np.arange(2))
    ax.set_yticks(np.arange(2))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_binary_sample_weights(text: str) -> list[float]:
    values = base.parse_float_list(text)
    if len(values) != 2:
        raise ValueError(
            "class-sample-weights debe tener 2 valores: peso_TYPE_II,peso_TYPE_IV"
        )
    total = sum(values)
    if total <= 0:
        raise ValueError("La suma de class-sample-weights debe ser mayor que 0.")
    return [float(v / total) for v in values]


def print_split_summary(name: str, df: pd.DataFrame) -> None:
    counts = df["binary_label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    total = int(len(df))
    print(f"[INFO] {name}: {total} muestras")
    for cls in CLASS_NAMES:
        n = int(counts.loc[cls])
        pct = 100.0 * n / max(total, 1)
        print(f"       {cls}: {n} ({pct:.2f}%)")

    original = df["original_label"].value_counts().reindex(ORIGINAL_LABELS, fill_value=0)
    print(
        "       composición original: "
        f"II={int(original['II'])}, IV={int(original['IV'])}"
    )


def load_model3_dataframe(
    dataset_root: Path,
    mask_column: str,
    max_samples_per_class: int | None,
    seed: int,
) -> pd.DataFrame:
    """Carga el labels.csv original y conserva exclusivamente II e IV válidos."""
    df = base.load_labels_dataframe(
        dataset_root=dataset_root,
        mask_column=mask_column,
        max_samples_per_binary_class=max_samples_per_class,
        seed=seed,
    )

    # Refuerzo defensivo: nunca permitir III/NO_SRB en Modelo 3.
    df = df[df["original_label"].isin(ORIGINAL_LABELS)].copy()
    df["label_id"] = df["original_label"].map(CLASS_TO_ID).astype(np.int32)
    df["binary_label"] = df["label_id"].map(ID_TO_CLASS)

    if df.empty:
        raise ValueError("No quedan muestras II/IV válidas para el Modelo 3.")

    return df.reset_index(drop=True)


# ============================================================
# TF.DATA
# ============================================================

def make_balanced_train_dataset(
    train_df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    class_sample_weights: list[float],
    augment_type_ii: bool,
    augment_type_iv: bool,
    seed: int,
    gaussian_noise_std: float,
    brightness_delta: float,
    contrast_low: float,
    contrast_high: float,
    translation_width_factor: float,
) -> tf.data.Dataset:
    """
    Sampling directo entre las dos clases del Modelo 3.

    Default:
        TYPE_II = 0.50
        TYPE_IV = 0.50

    El dataset físico original no se modifica; el balanceo ocurre únicamente en
    el flujo de entrenamiento.
    """
    ii_df = train_df[train_df["original_label"].eq("II")].copy()
    iv_df = train_df[train_df["original_label"].eq("IV")].copy()

    if ii_df.empty:
        raise ValueError("No hay muestras TYPE II en train.")
    if iv_df.empty:
        raise ValueError("No hay muestras TYPE IV en train.")

    ds_ii = base.make_class_dataset(
        sub_df=ii_df,
        image_size=image_size,
        augment=augment_type_ii,
        seed=seed + 20,
        gaussian_noise_std=gaussian_noise_std,
        brightness_delta=brightness_delta,
        contrast_low=contrast_low,
        contrast_high=contrast_high,
        translation_width_factor=translation_width_factor,
    )

    ds_iv = base.make_class_dataset(
        sub_df=iv_df,
        image_size=image_size,
        augment=augment_type_iv,
        seed=seed + 40,
        gaussian_noise_std=gaussian_noise_std,
        brightness_delta=brightness_delta,
        contrast_low=contrast_low,
        contrast_high=contrast_high,
        translation_width_factor=translation_width_factor,
    )

    ds = tf.data.Dataset.sample_from_datasets(
        [ds_ii, ds_iv],
        weights=class_sample_weights,
        seed=seed,
    )
    ds = ds.batch(batch_size, drop_remainder=False)
    return ds.prefetch(AUTOTUNE)


def make_eval_dataset(
    df: pd.DataFrame,
    image_size: int,
    batch_size: int,
) -> tf.data.Dataset:
    return base.make_eval_dataset(df, image_size, batch_size)


def collect_labels_from_dataset(ds: tf.data.Dataset) -> np.ndarray:
    labels = []
    for _, y_batch in ds:
        labels.append(y_batch.numpy())
    if not labels:
        return np.array([], dtype=np.int32)
    return np.concatenate(labels).astype(np.int32)


# ============================================================
# MODELO VGG16: TYPE II vs TYPE IV
# ============================================================

def build_vgg16_binary_model(
    image_size: int,
    dense_units: int,
    dropout: float,
    learning_rate: float,
    train_base: bool,
    unfreeze_last_block: bool,
    unfreeze_from_block: str,
    head_type: str,
) -> keras.Model:
    inputs = keras.Input(shape=(image_size, image_size, 3))

    base_model = VGG16(
        weights="imagenet",
        include_top=False,
        input_tensor=inputs,
    )

    if train_base:
        base_model.trainable = True
        effective_unfreeze = "all"
    else:
        base_model.trainable = False
        effective_unfreeze = str(unfreeze_from_block).strip().lower()

        if unfreeze_last_block and effective_unfreeze == "none":
            effective_unfreeze = "block5"

        if effective_unfreeze != "none":
            base_model.trainable = True

            if effective_unfreeze == "block5":
                trainable_prefixes = ("block5",)
            elif effective_unfreeze == "block4":
                trainable_prefixes = ("block4", "block5")
            else:
                raise ValueError(
                    "unfreeze_from_block debe ser 'none', 'block5' o 'block4'."
                )

            for layer in base_model.layers:
                layer.trainable = layer.name.startswith(trainable_prefixes)

    print("[INFO] Estado de entrenamiento de VGG16:")
    print(f"       train_base: {train_base}")
    print(f"       unfreeze_from_block: {unfreeze_from_block}")
    print(f"       effective_unfreeze: {effective_unfreeze}")
    print(f"       head_type: {head_type}")
    n_trainable = sum(int(layer.trainable) for layer in base_model.layers)
    print(f"       capas entrenables VGG16: {n_trainable}/{len(base_model.layers)}")

    x = base_model.output
    if head_type == "thesis":
        x = layers.AveragePooling2D(pool_size=(3, 3), name="avg_pool_3x3")(x)
        x = layers.Flatten(name="flatten")(x)
    elif head_type == "gap":
        x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    else:
        raise ValueError("head_type debe ser 'thesis' o 'gap'.")

    x = layers.Dense(int(dense_units), activation="relu", name="dense_head")(x)
    x = layers.Dropout(float(dropout), name="dropout_head")(x)
    outputs = layers.Dense(
        1,
        activation="sigmoid",
        dtype="float32",
        name="type_iv_probability",
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
            keras.metrics.Precision(name="precision", thresholds=0.5),
            keras.metrics.Recall(name="recall", thresholds=0.5),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


# ============================================================
# CALLBACK DE VALIDATION
# ============================================================

class ValidationBinaryMetricsCallback(keras.callbacks.Callback):
    def __init__(self, val_ds: tf.data.Dataset, threshold: float) -> None:
        super().__init__()
        self.val_ds = val_ds
        self.threshold = float(threshold)
        self.y_true = collect_labels_from_dataset(val_ds)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        y_prob = self.model.predict(self.val_ds, verbose=0).reshape(-1)
        y_pred = (y_prob >= self.threshold).astype(np.int32)

        macro_f1 = f1_score(
            self.y_true, y_pred, labels=[0, 1], average="macro", zero_division=0
        )
        bal_acc = balanced_accuracy_score(self.y_true, y_pred)
        type_iv_f1 = f1_score(
            self.y_true, y_pred, pos_label=1, average="binary", zero_division=0
        )

        logs["val_macro_f1"] = float(macro_f1)
        logs["val_balanced_accuracy"] = float(bal_acc)
        logs["val_type_iv_f1"] = float(type_iv_f1)

        print(
            f" - val_macro_f1: {macro_f1:.4f}"
            f" - val_balanced_accuracy: {bal_acc:.4f}"
            f" - val_type_iv_f1: {type_iv_f1:.4f}"
        )


# ============================================================
# EVALUACIÓN
# ============================================================

def evaluate_model_on_dataset(
    model: keras.Model,
    ds: tf.data.Dataset,
    threshold: float,
) -> tuple[dict[str, Any], np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    y_true = collect_labels_from_dataset(ds)
    y_prob = model.predict(ds, verbose=0).reshape(-1)
    y_pred = (y_prob >= threshold).astype(np.int32)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)
    weighted_f1 = f1_score(
        y_true, y_pred, labels=[0, 1], average="weighted", zero_division=0
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).T

    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")

    tn, fp, fn, tp = cm.ravel()
    fnr = fn / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "roc_auc": float(auc),
        "precision_TYPE_II": float(precision[0]),
        "precision_TYPE_IV": float(precision[1]),
        "recall_TYPE_II": float(recall[0]),
        "recall_TYPE_IV": float(recall[1]),
        "f1_TYPE_II": float(f1[0]),
        "f1_TYPE_IV": float(f1[1]),
        "support_TYPE_II": int(support[0]),
        "support_TYPE_IV": int(support[1]),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fnr_TYPE_IV": float(fnr),
        "fpr_TYPE_IV": float(fpr),
    }
    return metrics, cm, report_df, y_prob, y_pred


def save_evaluation_outputs(
    output_dir: Path,
    prefix: str,
    metrics: dict[str, Any],
    cm: np.ndarray,
    report_df: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / f"{prefix}_metrics.json", metrics)
    save_confusion_matrix_csv(cm, output_dir / f"{prefix}_confusion_matrix.csv")
    save_confusion_matrix_png(
        cm,
        output_dir / f"{prefix}_confusion_matrix.png",
        title=f"{prefix}: TYPE II vs TYPE IV",
    )
    report_df.to_csv(
        output_dir / f"{prefix}_classification_report.csv", encoding="utf-8"
    )


def build_predictions_dataframe(
    source_df: pd.DataFrame,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    if len(source_df) != len(y_prob):
        raise ValueError(
            f"Cantidad de filas ({len(source_df)}) != predicciones ({len(y_prob)})."
        )

    out = source_df.copy().reset_index(drop=True)
    out["prob_TYPE_IV"] = y_prob.astype(float)
    out["prob_TYPE_II"] = 1.0 - out["prob_TYPE_IV"]
    out["predicted_id"] = y_pred.astype(np.int32)
    out["predicted_label"] = out["predicted_id"].map(ID_TO_CLASS)
    out["is_correct"] = out["predicted_id"].eq(out["label_id"])
    return out


def export_predictions(
    predictions_df: pd.DataFrame,
    output_dir: Path,
    export_images: bool,
) -> None:
    predictions_root = output_dir / "predictions"
    predictions_root.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(
        predictions_root / "all_predictions.csv", index=False, encoding="utf-8"
    )

    for class_name in CLASS_NAMES:
        class_dir = predictions_root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        class_df = predictions_df[
            predictions_df["predicted_label"].eq(class_name)
        ].copy()
        class_df.to_csv(class_dir / "predictions.csv", index=False, encoding="utf-8")

        if not export_images:
            continue

        images_dir = class_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        for row_idx, row in class_df.reset_index(drop=True).iterrows():
            src = Path(str(row["image_path"]))
            if src.exists():
                shutil.copy2(src, images_dir / f"{row_idx:06d}_{src.name}")


def save_station_breakdown(predictions_df: pd.DataFrame, output_path: Path) -> None:
    rows = []
    for station in sorted(predictions_df["station"].astype(str).unique()):
        station_df = predictions_df[
            predictions_df["station"].astype(str).eq(station)
        ]
        for original_label, expected_id in [("II", 0), ("IV", 1)]:
            sub = station_df[station_df["original_label"].eq(original_label)]
            support = int(len(sub))
            rows.append({
                "station": station,
                "original_label": original_label,
                "support": support,
                "correct": int(sub["predicted_id"].eq(expected_id).sum()),
                "recall": float(sub["predicted_id"].eq(expected_id).mean())
                if support > 0 else float("nan"),
                "predicted_TYPE_II": int(sub["predicted_label"].eq("TYPE_II").sum()),
                "predicted_TYPE_IV": int(sub["predicted_label"].eq("TYPE_IV").sum()),
            })
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8")


# ============================================================
# UNA CONFIGURACIÓN DEL GRID
# ============================================================

def run_one_configuration(
    config_id: int,
    total_configs: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    run_dir: Path,
    image_size: int,
    batch_size: int,
    learning_rate: float,
    dense_units: int,
    dropout: float,
    epochs: int,
    patience: int,
    steps_multiplier: float,
    class_sample_weights: list[float],
    augment_type_ii: bool,
    augment_type_iv: bool,
    seed: int,
    train_base: bool,
    unfreeze_last_block: bool,
    unfreeze_from_block: str,
    gaussian_noise_std: float,
    brightness_delta: float,
    contrast_low: float,
    contrast_high: float,
    translation_width_factor: float,
    threshold: float,
    head_type: str,
    export_images: bool,
) -> dict[str, Any]:
    config_name = (
        f"is{image_size}_bs{batch_size}_lr{base.slug_float(learning_rate)}_"
        f"du{dense_units}_do{base.slug_float(dropout)}_{head_type}"
    )
    config_dir = run_dir / config_name
    config_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"[INFO] Configuración {config_id}/{total_configs}: {config_name}")
    print("=" * 80)

    tf.keras.backend.clear_session()

    train_ds = make_balanced_train_dataset(
        train_df=train_df,
        image_size=image_size,
        batch_size=batch_size,
        class_sample_weights=class_sample_weights,
        augment_type_ii=augment_type_ii,
        augment_type_iv=augment_type_iv,
        seed=seed,
        gaussian_noise_std=gaussian_noise_std,
        brightness_delta=brightness_delta,
        contrast_low=contrast_low,
        contrast_high=contrast_high,
        translation_width_factor=translation_width_factor,
    )
    val_ds = make_eval_dataset(val_df, image_size, batch_size)
    test_ds = make_eval_dataset(test_df, image_size, batch_size)

    model = build_vgg16_binary_model(
        image_size=image_size,
        dense_units=dense_units,
        dropout=dropout,
        learning_rate=learning_rate,
        train_base=train_base,
        unfreeze_last_block=unfreeze_last_block,
        unfreeze_from_block=unfreeze_from_block,
        head_type=head_type,
    )

    model.summary(print_fn=lambda x: print(f"[MODEL] {x}"))

    steps_per_epoch = max(
        1,
        int(math.ceil(len(train_df) / batch_size) * float(steps_multiplier)),
    )

    best_model_path = config_dir / "best_model.keras"
    last_model_path = config_dir / "last_model.keras"

    callbacks = [
        ValidationBinaryMetricsCallback(val_ds=val_ds, threshold=threshold),
        keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    start = time.monotonic()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=1,
    )
    train_seconds = time.monotonic() - start
    model.save(last_model_path)

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(config_dir / "history.csv", index=False, encoding="utf-8")

    best_model = (
        keras.models.load_model(best_model_path)
        if best_model_path.exists()
        else model
    )

    val_metrics, val_cm, val_report, val_prob, val_pred = evaluate_model_on_dataset(
        best_model, val_ds, threshold
    )
    test_metrics, test_cm, test_report, test_prob, test_pred = evaluate_model_on_dataset(
        best_model, test_ds, threshold
    )

    save_evaluation_outputs(config_dir, "val", val_metrics, val_cm, val_report)
    save_evaluation_outputs(config_dir, "test", test_metrics, test_cm, test_report)

    val_predictions = build_predictions_dataframe(val_df, val_prob, val_pred)
    test_predictions = build_predictions_dataframe(test_df, test_prob, test_pred)
    val_predictions.to_csv(config_dir / "val_predictions.csv", index=False, encoding="utf-8")
    test_predictions.to_csv(config_dir / "test_predictions.csv", index=False, encoding="utf-8")

    export_predictions(test_predictions, config_dir, export_images)
    save_station_breakdown(
        test_predictions,
        config_dir / "test_breakdown_by_station.csv",
    )

    epochs_run = int(len(history.epoch))
    best_val_macro_f1_history = (
        float(hist_df["val_macro_f1"].max())
        if "val_macro_f1" in hist_df.columns else float("nan")
    )

    result_row = {
        "config_id": config_id,
        "config_name": config_name,
        "config_dir": str(config_dir),
        "task": "TYPE_II_vs_TYPE_IV",
        "positive_class": "TYPE_IV",
        "image_size": image_size,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "dense_units": dense_units,
        "dropout": dropout,
        "head_type": head_type,
        "threshold": threshold,
        "train_base": train_base,
        "unfreeze_last_block": unfreeze_last_block,
        "unfreeze_from_block": unfreeze_from_block,
        "class_sample_weights_TYPE_II_TYPE_IV": class_sample_weights,
        "augment_TYPE_II": augment_type_ii,
        "augment_TYPE_IV": augment_type_iv,
        "epochs_run": epochs_run,
        "steps_per_epoch": steps_per_epoch,
        "train_seconds": train_seconds,
        "seconds_per_epoch": train_seconds / max(epochs_run, 1),
        "best_val_macro_f1_history": best_val_macro_f1_history,
        "val_accuracy": val_metrics["accuracy"],
        "val_balanced_accuracy": val_metrics["balanced_accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_roc_auc": val_metrics["roc_auc"],
        "val_precision_TYPE_II": val_metrics["precision_TYPE_II"],
        "val_recall_TYPE_II": val_metrics["recall_TYPE_II"],
        "val_f1_TYPE_II": val_metrics["f1_TYPE_II"],
        "val_precision_TYPE_IV": val_metrics["precision_TYPE_IV"],
        "val_recall_TYPE_IV": val_metrics["recall_TYPE_IV"],
        "val_f1_TYPE_IV": val_metrics["f1_TYPE_IV"],
        "val_fnr_TYPE_IV": val_metrics["fnr_TYPE_IV"],
        "val_fpr_TYPE_IV": val_metrics["fpr_TYPE_IV"],
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_roc_auc": test_metrics["roc_auc"],
        "test_precision_TYPE_II": test_metrics["precision_TYPE_II"],
        "test_recall_TYPE_II": test_metrics["recall_TYPE_II"],
        "test_f1_TYPE_II": test_metrics["f1_TYPE_II"],
        "test_precision_TYPE_IV": test_metrics["precision_TYPE_IV"],
        "test_recall_TYPE_IV": test_metrics["recall_TYPE_IV"],
        "test_f1_TYPE_IV": test_metrics["f1_TYPE_IV"],
        "test_fnr_TYPE_IV": test_metrics["fnr_TYPE_IV"],
        "test_fpr_TYPE_IV": test_metrics["fpr_TYPE_IV"],
        "best_model_path": str(best_model_path),
        "last_model_path": str(last_model_path),
        "prediction_type_ii_csv": str(config_dir / "predictions" / "TYPE_II" / "predictions.csv"),
        "prediction_type_iv_csv": str(config_dir / "predictions" / "TYPE_IV" / "predictions.csv"),
        "test_breakdown_by_station_csv": str(config_dir / "test_breakdown_by_station.csv"),
    }

    write_json(config_dir / "result_summary.json", result_row)

    print(f"[INFO] Tiempo de entrenamiento: {timedelta(seconds=train_seconds)}")
    print(
        f"[INFO] TEST: acc={test_metrics['accuracy']:.4f}, "
        f"bal_acc={test_metrics['balanced_accuracy']:.4f}, "
        f"macro_f1={test_metrics['macro_f1']:.4f}, "
        f"AUC={test_metrics['roc_auc']:.4f}, "
        f"recall_II={test_metrics['recall_TYPE_II']:.4f}, "
        f"recall_IV={test_metrics['recall_TYPE_IV']:.4f}, "
        f"FNR_IV={test_metrics['fnr_TYPE_IV']:.4f}, "
        f"FPR_IV={test_metrics['fpr_TYPE_IV']:.4f}"
    )

    return result_row


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grid search VGG16 Modelo 3 con máscaras: TYPE II vs TYPE IV."
    )

    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="pchip_vgg16_model3_typeII_vs_typeIV_original_frozen_v1",
    )
    parser.add_argument("--mask-column", type=str, default="mask_path")

    parser.add_argument("--image-sizes", type=str, default="224")
    parser.add_argument("--batch-sizes", type=str, default="8,16")
    parser.add_argument("--learning-rates", type=str, default="1e-5,1e-6")
    parser.add_argument("--dense-units", type=str, default="128,256")
    parser.add_argument("--dropouts", type=str, default="0.5")
    parser.add_argument(
        "--head-type", type=str, default="thesis", choices=["thesis", "gap"]
    )

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--steps-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--class-sample-weights",
        type=str,
        default="0.50,0.50",
        help="Orden: TYPE_II,TYPE_IV.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Probabilidad mínima para predecir TYPE_IV.",
    )

    parser.add_argument("--gaussian-noise-std", type=float, default=3.0)
    parser.add_argument("--brightness-delta", type=float, default=8.0)
    parser.add_argument("--contrast-low", type=float, default=0.9)
    parser.add_argument("--contrast-high", type=float, default=1.1)
    parser.add_argument("--translation-width-factor", type=float, default=0.10)

    parser.add_argument(
        "--augment-type-ii",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--augment-type-iv",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument("--train-base", action="store_true")
    parser.add_argument("--unfreeze-last-block", action="store_true")
    parser.add_argument(
        "--unfreeze-from-block",
        type=str,
        default="none",
        choices=["none", "block5", "block4"],
    )
    parser.add_argument("--max-samples-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--export-predicted-images", action="store_true")

    args = parser.parse_args()

    if not 0.0 < float(args.threshold) < 1.0:
        raise ValueError("threshold debe estar entre 0 y 1.")

    unfreeze_from_block = str(args.unfreeze_from_block).strip().lower()
    if bool(args.unfreeze_last_block) and unfreeze_from_block == "none":
        unfreeze_from_block = "block5"

    image_sizes = base.parse_int_list(args.image_sizes)
    batch_sizes = base.parse_int_list(args.batch_sizes)
    learning_rates = base.parse_float_list(args.learning_rates)
    dense_units_list = base.parse_int_list(args.dense_units)
    dropout_list = base.parse_float_list(args.dropouts)
    class_sample_weights = parse_binary_sample_weights(args.class_sample_weights)

    if args.head_type == "thesis" and any(size < 96 for size in image_sizes):
        raise ValueError("Con --head-type thesis use image_size >= 96.")

    base.set_reproducibility(args.seed, bool(args.deterministic))
    base.configure_gpu_memory_growth()
    base.configure_mixed_precision(bool(args.mixed_precision))

    run_dir = args.runs_root / args.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("\n[INFO] MODELO 3 VGG16: TYPE II vs TYPE IV")
    print(f"[INFO] TensorFlow version: {tf.__version__}")
    print(f"[INFO] Dataset original: {args.dataset_root}")
    print(f"[INFO] Run dir: {run_dir}")
    print(f"[INFO] Positive class: {POSITIVE_CLASS}")
    print(f"[INFO] Sampling TYPE_II/TYPE_IV: {class_sample_weights}")
    print(f"[INFO] Threshold TYPE_IV: {args.threshold}")
    print(f"[INFO] Augment TYPE_II: {args.augment_type_ii}")
    print(f"[INFO] Augment TYPE_IV: {args.augment_type_iv}\n")

    df = load_model3_dataframe(
        dataset_root=args.dataset_root,
        mask_column=args.mask_column,
        max_samples_per_class=args.max_samples_per_class,
        seed=args.seed,
    )

    print("[INFO] Dataset Modelo 3 cargado:")
    print(df["binary_label"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_string())
    print("[INFO] Conteo por estación y clase:")
    print(pd.crosstab(df["station"], df["binary_label"]).to_string())
    print()

    train_df, val_df, test_df = base.split_train_val_test(
        df=df,
        val_size=float(args.val_size),
        test_size=float(args.test_size),
        seed=int(args.seed),
    )

    print_split_summary("Train", train_df)
    print_split_summary("Validation", val_df)
    print_split_summary("Test", test_df)

    train_df.to_csv(run_dir / "split_train.csv", index=False, encoding="utf-8")
    val_df.to_csv(run_dir / "split_val.csv", index=False, encoding="utf-8")
    test_df.to_csv(run_dir / "split_test.csv", index=False, encoding="utf-8")

    experiment_config = {
        "task": "TYPE_II_vs_TYPE_IV",
        "positive_class": "TYPE_IV",
        "dataset_variant": "original_dataset_filtered_to_II_IV",
        "dataset_root": str(args.dataset_root),
        "runs_root": str(args.runs_root),
        "experiment_name": args.experiment_name,
        "mask_column": args.mask_column,
        "image_sizes": image_sizes,
        "batch_sizes": batch_sizes,
        "learning_rates": learning_rates,
        "dense_units": dense_units_list,
        "dropouts": dropout_list,
        "head_type": args.head_type,
        "threshold": float(args.threshold),
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "val_size": float(args.val_size),
        "test_size": float(args.test_size),
        "steps_multiplier": float(args.steps_multiplier),
        "class_sample_weights_TYPE_II_TYPE_IV": class_sample_weights,
        "augment_TYPE_II": bool(args.augment_type_ii),
        "augment_TYPE_IV": bool(args.augment_type_iv),
        "gaussian_noise_std": float(args.gaussian_noise_std),
        "brightness_delta": float(args.brightness_delta),
        "contrast_low": float(args.contrast_low),
        "contrast_high": float(args.contrast_high),
        "translation_width_factor": float(args.translation_width_factor),
        "train_base": bool(args.train_base),
        "unfreeze_from_block": unfreeze_from_block,
        "seed": int(args.seed),
        "mixed_precision": bool(args.mixed_precision),
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
    }
    write_json(run_dir / "experiment_config.json", experiment_config)

    configs = list(itertools.product(
        image_sizes,
        batch_sizes,
        learning_rates,
        dense_units_list,
        dropout_list,
    ))

    print(f"\n[INFO] Total configuraciones grid search: {len(configs)}\n")

    grid_rows: list[dict[str, Any]] = []
    grid_csv = run_dir / "grid_search_results.csv"

    for idx, (image_size, batch_size, learning_rate, dense_units, dropout) in enumerate(
        tqdm(configs, desc="Grid search TYPE II vs TYPE IV", unit="config"),
        start=1,
    ):
        row = run_one_configuration(
            config_id=idx,
            total_configs=len(configs),
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            run_dir=run_dir,
            image_size=int(image_size),
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            dense_units=int(dense_units),
            dropout=float(dropout),
            epochs=int(args.epochs),
            patience=int(args.patience),
            steps_multiplier=float(args.steps_multiplier),
            class_sample_weights=class_sample_weights,
            augment_type_ii=bool(args.augment_type_ii),
            augment_type_iv=bool(args.augment_type_iv),
            seed=int(args.seed),
            train_base=bool(args.train_base),
            unfreeze_last_block=bool(args.unfreeze_last_block),
            unfreeze_from_block=unfreeze_from_block,
            gaussian_noise_std=float(args.gaussian_noise_std),
            brightness_delta=float(args.brightness_delta),
            contrast_low=float(args.contrast_low),
            contrast_high=float(args.contrast_high),
            translation_width_factor=float(args.translation_width_factor),
            threshold=float(args.threshold),
            head_type=str(args.head_type),
            export_images=bool(args.export_predicted_images),
        )

        grid_rows.append(row)
        grid_df = pd.DataFrame(grid_rows).sort_values(
            [
                "val_macro_f1",
                "val_balanced_accuracy",
                "val_roc_auc",
                "val_recall_TYPE_II",
                "val_recall_TYPE_IV",
            ],
            ascending=False,
        )
        grid_df.to_csv(grid_csv, index=False, encoding="utf-8")

        best = grid_df.iloc[0]
        print("\n[INFO] Mejor configuración hasta ahora:")
        print(best[[
            "config_name",
            "val_macro_f1",
            "val_balanced_accuracy",
            "val_roc_auc",
            "val_recall_TYPE_II",
            "val_recall_TYPE_IV",
            "val_fnr_TYPE_IV",
            "val_fpr_TYPE_IV",
            "test_macro_f1",
            "test_balanced_accuracy",
            "test_fnr_TYPE_IV",
            "test_fpr_TYPE_IV",
        ]].to_string())
        print()

    final_grid_df = pd.DataFrame(grid_rows).sort_values(
        [
            "val_macro_f1",
            "val_balanced_accuracy",
            "val_roc_auc",
            "val_recall_TYPE_II",
            "val_recall_TYPE_IV",
        ],
        ascending=False,
    )
    final_grid_df.to_csv(grid_csv, index=False, encoding="utf-8")

    if not final_grid_df.empty:
        best_row = final_grid_df.iloc[0].to_dict()
        write_json(run_dir / "best_grid_config.json", best_row)

        print("\n" + "=" * 80)
        print("[INFO] GRID SEARCH MODELO 3 TERMINADO")
        print("=" * 80)
        print(pd.Series(best_row)[[
            "config_name",
            "image_size",
            "batch_size",
            "learning_rate",
            "dense_units",
            "dropout",
            "val_macro_f1",
            "val_balanced_accuracy",
            "val_roc_auc",
            "val_recall_TYPE_II",
            "val_recall_TYPE_IV",
            "val_fnr_TYPE_IV",
            "val_fpr_TYPE_IV",
            "test_macro_f1",
            "test_balanced_accuracy",
            "test_roc_auc",
            "test_recall_TYPE_II",
            "test_recall_TYPE_IV",
            "test_fnr_TYPE_IV",
            "test_fpr_TYPE_IV",
            "best_model_path",
        ]].to_string())
        print(f"\n[INFO] Resultados completos: {grid_csv}")
        print(f"[INFO] Mejor configuración: {run_dir / 'best_grid_config.json'}")


if __name__ == "__main__":
    main()
