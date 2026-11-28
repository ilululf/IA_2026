#!/usr/bin/env python3
"""
ETAPA 2 - MODELO 3: TYPE II vs TYPE IV

Parte del best_model.keras del mejor Modelo 3 Frozen (sampling 0.50/0.50).

Etapa 2:
- Carga el checkpoint ganador de Etapa 1.
- Mantiene congelados blocks 1-4 de VGG16.
- Descongela solamente block5.
- Mantiene entrenable la cabeza.
- Recompila con Adam y LR pequeño (default 1e-7).
- Usa el mismo dataset original y el mismo split reproducible (seed=7).
- Sampling train: TYPE_II / TYPE_IV = 0.50 / 0.50.
- Sin augmentation por defecto.
- TYPE_IV es la clase positiva.
- Guarda FNR/FPR de TYPE_IV en validation y test.
- Guarda breakdown por estación.

IMPORTANTE:
Este script debe estar en la misma carpeta que:
    train_vgg16_gridsearch_model3_typeII_vs_typeIV_v1.py
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import train_vgg16_gridsearch_model3_typeII_vs_typeIV_v1 as base


DEFAULT_DATASET_ROOT = Path(
    "/home/igonzalez/ecallisto/dataset_images_656_top6_pchip_gapfill_meanfreq_positive_50_870"
)

DEFAULT_STAGE1_MODEL = Path(
    "/home/igonzalez/ecallisto/ecallisto-srb-ai/training_runs/"
    "pchip_vgg16_model3_typeII_vs_typeIV_original_frozen_v1/"
    "is224_bs16_lr1em05_du256_do0p5_thesis/"
    "best_model.keras"
)

DEFAULT_RUNS_ROOT = Path(
    "/home/igonzalez/ecallisto/ecallisto-srb-ai/training_runs"
)

DEFAULT_EXPERIMENT_NAME = (
    "pchip_vgg16_model3_typeII_vs_typeIV_stage2_block5_w050_050_lr1em07_v3"
)


def configure_stage2_model(model: keras.Model, learning_rate: float) -> keras.Model:
    """Congela blocks1-4 y descongela block5 + cabeza."""
    head_names = {
        "avg_pool_3x3",
        "global_avg_pool",
        "flatten",
        "dense_head",
        "dropout_head",
        "type_iv_probability",
    }

    for layer in model.layers:
        if layer.name.startswith("block5"):
            layer.trainable = True
        elif layer.name in head_names:
            layer.trainable = True
        else:
            layer.trainable = False

    print("\n[INFO] Estado de capas para ETAPA 2:")
    for block in ["block1", "block2", "block3", "block4", "block5"]:
        block_layers = [
            layer for layer in model.layers
            if layer.name.startswith(block)
        ]
        n_trainable = sum(int(layer.trainable) for layer in block_layers)
        print(f"  {block}: {n_trainable}/{len(block_layers)} capas entrenables")

    head_trainable = [
        layer.name for layer in model.layers
        if layer.name in head_names and layer.trainable
    ]
    print(f"  cabeza entrenable: {head_trainable}")

    trainable_params = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    non_trainable_params = int(
        sum(np.prod(v.shape) for v in model.non_trainable_weights)
    )
    print(f"  parámetros entrenables: {trainable_params:,}")
    print(f"  parámetros no entrenables: {non_trainable_params:,}")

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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Etapa 2 Modelo 3: cargar el mejor Frozen TYPE II vs TYPE IV "
            "y hacer fine-tuning solamente de block5."
        )
    )

    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--stage1-model", type=Path, default=DEFAULT_STAGE1_MODEL)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument(
        "--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME
    )

    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-7)

    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--patience", type=int, default=12)

    # Se mantiene 0.50 durante el fine-tuning para seleccionar el checkpoint.
    # El tuning de threshold se realiza después usando validation.
    parser.add_argument("--threshold", type=float, default=0.50)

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
        "--augment-type-ii",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--augment-type-iv",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument("--gaussian-noise-std", type=float, default=3.0)
    parser.add_argument("--brightness-delta", type=float, default=8.0)
    parser.add_argument("--contrast-low", type=float, default=0.9)
    parser.add_argument("--contrast-high", type=float, default=1.1)
    parser.add_argument("--translation-width-factor", type=float, default=0.10)

    parser.add_argument("--mask-column", type=str, default="mask_path")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--export-predicted-images", action="store_true")

    args = parser.parse_args()

    if not 0.0 < float(args.threshold) < 1.0:
        raise ValueError("threshold debe estar entre 0 y 1.")

    dataset_root = args.dataset_root.expanduser().resolve()
    stage1_model_path = args.stage1_model.expanduser().resolve()
    runs_root = args.runs_root.expanduser().resolve()

    if not stage1_model_path.exists():
        raise FileNotFoundError(
            f"No existe el modelo de Etapa 1:\n{stage1_model_path}"
        )

    class_sample_weights = base.parse_binary_sample_weights(
        args.class_sample_weights
    )

    # Las utilidades de GPU/reproducibilidad vienen del módulo base del Modelo 2
    # que ya utiliza el script principal del Modelo 3.
    base.base.set_reproducibility(
        seed=args.seed,
        deterministic=bool(args.deterministic),
    )
    base.base.configure_gpu_memory_growth()
    base.base.configure_mixed_precision(enabled=bool(args.mixed_precision))

    run_dir = runs_root / args.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("[INFO] MODELO 3 - ETAPA 2 - BLOCK5")
    print("=" * 80)
    print(f"[INFO] Dataset: {dataset_root}")
    print(f"[INFO] Modelo Etapa 1: {stage1_model_path}")
    print(f"[INFO] Salida: {run_dir}")
    print(f"[INFO] Batch size: {args.batch_size}")
    print(f"[INFO] LR fine-tuning: {args.learning_rate}")
    print(f"[INFO] Threshold entrenamiento: {args.threshold}")
    print(f"[INFO] Sampling TYPE_II/TYPE_IV: {class_sample_weights}")
    print(
        "[INFO] Augmentation: "
        f"TYPE_II={args.augment_type_ii}, TYPE_IV={args.augment_type_iv}"
    )

    # ============================================================
    # MISMO DATASET Y MISMO SPLIT QUE ETAPA 1
    # ============================================================
    df = base.load_model3_dataframe(
        dataset_root=dataset_root,
        mask_column=args.mask_column,
        max_samples_per_class=None,
        seed=args.seed,
    )

    train_df, val_df, test_df = base.base.split_train_val_test(
        df=df,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )

    base.print_split_summary("TRAIN", train_df)
    base.print_split_summary("VALIDATION", val_df)
    base.print_split_summary("TEST", test_df)

    train_df.to_csv(run_dir / "split_train.csv", index=False, encoding="utf-8")
    val_df.to_csv(run_dir / "split_val.csv", index=False, encoding="utf-8")
    test_df.to_csv(run_dir / "split_test.csv", index=False, encoding="utf-8")

    train_ds = base.make_balanced_train_dataset(
        train_df=train_df,
        image_size=args.image_size,
        batch_size=args.batch_size,
        class_sample_weights=class_sample_weights,
        augment_type_ii=bool(args.augment_type_ii),
        augment_type_iv=bool(args.augment_type_iv),
        seed=args.seed,
        gaussian_noise_std=args.gaussian_noise_std,
        brightness_delta=args.brightness_delta,
        contrast_low=args.contrast_low,
        contrast_high=args.contrast_high,
        translation_width_factor=args.translation_width_factor,
    )

    val_ds = base.make_eval_dataset(
        val_df,
        args.image_size,
        args.batch_size,
    )
    test_ds = base.make_eval_dataset(
        test_df,
        args.image_size,
        args.batch_size,
    )

    # ============================================================
    # CARGAR CHECKPOINT GANADOR DE ETAPA 1
    # ============================================================
    print("\n[INFO] Cargando best_model.keras de Etapa 1...")
    model = keras.models.load_model(stage1_model_path)

    model = configure_stage2_model(
        model=model,
        learning_rate=args.learning_rate,
    )

    model.summary(print_fn=lambda x: print(f"[MODEL] {x}"))

    steps_per_epoch = max(
        1,
        int(
            math.ceil(len(train_df) / args.batch_size)
            * float(args.steps_multiplier)
        ),
    )

    best_model_path = run_dir / "best_model.keras"
    last_model_path = run_dir / "last_model.keras"

    callbacks = [
        base.ValidationBinaryMetricsCallback(
            val_ds=val_ds,
            threshold=args.threshold,
        ),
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
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1",
            mode="max",
            factor=0.5,
            patience=max(3, args.patience // 3),
            min_lr=1e-9,
            verbose=1,
        ),
    ]

    # ============================================================
    # FINE-TUNING BLOCK5
    # ============================================================
    start = time.monotonic()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    train_seconds = time.monotonic() - start

    model.save(last_model_path)

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(
        run_dir / "history.csv",
        index=False,
        encoding="utf-8",
    )

    if best_model_path.exists():
        best_model = keras.models.load_model(best_model_path)
    else:
        best_model = model

    (
        val_metrics,
        val_cm,
        val_report,
        val_prob,
        val_pred,
    ) = base.evaluate_model_on_dataset(
        best_model,
        val_ds,
        threshold=args.threshold,
    )

    (
        test_metrics,
        test_cm,
        test_report,
        test_prob,
        test_pred,
    ) = base.evaluate_model_on_dataset(
        best_model,
        test_ds,
        threshold=args.threshold,
    )

    base.save_evaluation_outputs(
        run_dir, "val", val_metrics, val_cm, val_report
    )
    base.save_evaluation_outputs(
        run_dir, "test", test_metrics, test_cm, test_report
    )

    val_predictions = base.build_predictions_dataframe(
        val_df, val_prob, val_pred
    )
    test_predictions = base.build_predictions_dataframe(
        test_df, test_prob, test_pred
    )

    val_predictions.to_csv(
        run_dir / "val_predictions.csv", index=False, encoding="utf-8"
    )
    test_predictions.to_csv(
        run_dir / "test_predictions.csv", index=False, encoding="utf-8"
    )

    base.export_predictions(
        test_predictions,
        run_dir,
        bool(args.export_predicted_images),
    )

    breakdown_path = run_dir / "test_breakdown_by_station.csv"
    base.save_station_breakdown(test_predictions, breakdown_path)

    epochs_run = int(len(history.epoch))
    best_val_macro_f1_history = (
        float(history_df["val_macro_f1"].max())
        if "val_macro_f1" in history_df.columns
        else float("nan")
    )

    result = {
        "stage": 2,
        "task": "TYPE_II_vs_TYPE_IV",
        "positive_class": "TYPE_IV",
        "source_stage1_model": str(stage1_model_path),
        "dataset_root": str(dataset_root),
        "run_dir": str(run_dir),

        "image_size": int(args.image_size),
        "batch_size": int(args.batch_size),
        "learning_rate_initial": float(args.learning_rate),

        "fine_tuned_blocks": ["block5"],
        "frozen_blocks": ["block1", "block2", "block3", "block4"],

        "class_sample_weights_TYPE_II_TYPE_IV": class_sample_weights,
        "augment_TYPE_II": bool(args.augment_type_ii),
        "augment_TYPE_IV": bool(args.augment_type_iv),
        "threshold": float(args.threshold),

        "epochs_run": epochs_run,
        "steps_per_epoch": int(steps_per_epoch),
        "train_seconds": float(train_seconds),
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
        "test_breakdown_by_station_csv": str(breakdown_path),
    }

    base.write_json(run_dir / "result_summary.json", result)

    print(f"\n[INFO] Tiempo de entrenamiento: {timedelta(seconds=train_seconds)}")
    print(
        f"[INFO] TEST: "
        f"acc={test_metrics['accuracy']:.4f}, "
        f"bal_acc={test_metrics['balanced_accuracy']:.4f}, "
        f"macro_f1={test_metrics['macro_f1']:.4f}, "
        f"AUC={test_metrics['roc_auc']:.4f}, "
        f"recall_II={test_metrics['recall_TYPE_II']:.4f}, "
        f"recall_IV={test_metrics['recall_TYPE_IV']:.4f}, "
        f"FNR_IV={test_metrics['fnr_TYPE_IV']:.4f}, "
        f"FPR_IV={test_metrics['fpr_TYPE_IV']:.4f}"
    )
    print(f"[INFO] Resultado: {run_dir / 'result_summary.json'}")


if __name__ == "__main__":
    main()
