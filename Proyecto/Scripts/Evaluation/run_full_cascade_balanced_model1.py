#!/usr/bin/env python3
"""
Cascada completa e-CALLISTO sobre dataset balanceado del Modelo 1:
  M1: SRB vs NO_SRB
  M2: TYPE III vs OTHER TYPES (II + IV)
  M3: TYPE II vs TYPE IV

No entrena. Solo realiza inferencia y evaluación.

Thresholds actuales:
  M1 SRB      = 0.42
  M2 TYPE III = 0.50
  M3 TYPE IV  = 0.48

Para una métrica final de tesis use --input-csv con un holdout final que no haya
participado en entrenamiento, selección de modelos ni tuning de thresholds.
Si se omite --input-csv, se usa dataset_root/labels.csv; eso sirve para
inferencia/diagnóstico, pero puede no ser una evaluación final válida.
"""

from __future__ import annotations

import argparse
import json
import time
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
)
from tensorflow import keras
from tensorflow.keras.applications.vgg16 import preprocess_input


DEFAULT_DATASET_ROOT = Path(
    "/home/igonzalez/ecallisto/dataset_images_balanced_model_1_srb_vs_no_srb"
)
DEFAULT_MODEL1 = Path(
    "/home/igonzalez/ecallisto/ecallisto-srb-ai/training_runs/"
    "pchip_vgg16_model1_srb_vs_no_srb_stage2_block5_w060_040_lr1em07_v5/"
    "best_model.keras"
)
DEFAULT_MODEL2 = Path(
    "/home/igonzalez/ecallisto/ecallisto-srb-ai/training_runs/"
    "pchip_vgg16_model2_v3_typeIII_vs_other_II060_IV040_frozen/"
    "is224_bs16_lr1em05_du256_do0p5_thesis/best_model.keras"
)
DEFAULT_MODEL3 = Path(
    "/home/igonzalez/ecallisto/ecallisto-srb-ai/training_runs/"
    "pchip_vgg16_model3_typeII_vs_typeIV_original_frozen_v1/"
    "is224_bs16_lr1em05_du256_do0p5_thesis/best_model.keras"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/igonzalez/ecallisto/ecallisto-srb-ai/training_runs/cascade_full_balanced_model1_v2"
)

FINAL_CLASSES = ["NO_SRB", "II", "III", "IV"]
AUTOTUNE = tf.data.AUTOTUNE

LABEL_ALIASES = {
    "NO_SRB": "NO_SRB", "NO SRB": "NO_SRB", "NO-SRB": "NO_SRB",
    "NOSRB": "NO_SRB", "NON_SRB": "NO_SRB", "NO_BURST": "NO_SRB",
    "II": "II", "TYPE II": "II", "TYPE_II": "II", "TYPE-II": "II",
    "III": "III", "TYPE III": "III", "TYPE_III": "III", "TYPE-III": "III",
    "IV": "IV", "TYPE IV": "IV", "TYPE_IV": "IV", "TYPE-IV": "IV",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def canonicalize_label(value: Any) -> str:
    label = " ".join(str(value).strip().upper().split())
    return LABEL_ALIASES.get(label, label)


def resolve_path(path_value: str, dataset_root: Path) -> str:
    raw = str(path_value).strip()
    if not raw or raw.lower() == "nan":
        return raw
    p = Path(raw)
    if p.exists():
        return str(p)

    normalized = raw.replace("\\", "/")
    parts = [x for x in normalized.split("/") if x]
    if dataset_root.name in parts:
        i = parts.index(dataset_root.name)
        return str(dataset_root.joinpath(*parts[i + 1:]))
    for anchor in ["images", "masks", "scientific_masks", "gapfill_masks"]:
        if anchor in parts:
            i = parts.index(anchor)
            return str(dataset_root.joinpath(*parts[i:]))
    return str(dataset_root / normalized)


def configure_gpu() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[INFO] GPU detectada: {gpus}" if gpus else "[INFO] GPU no detectada; CPU.")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as exc:
            print(f"[WARN] memory_growth: {exc}")


def load_evaluation_df(dataset_root: Path, input_csv: Path | None, mask_column: str) -> pd.DataFrame:
    csv_path = input_csv if input_csv is not None else dataset_root / "labels.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No existe: {csv_path}")

    df = pd.read_csv(csv_path).copy()

    # Para evaluar la cascada completa necesitamos conocer la clase original
    # de cada muestra: NO_SRB, II, III o IV. En datasets balanceados para M1
    # puede existir además una etiqueta binaria SRB/NO_SRB; esa etiqueta sola
    # no alcanza para calcular la matriz de confusión final de 4 clases.
    candidate_label_cols = [
        c for c in ["final_label", "original_label", "source_label", "label"]
        if c in df.columns
    ]

    label_col = None
    for c in candidate_label_cols:
        normalized = df[c].map(canonicalize_label)
        supported = normalized.isin(FINAL_CLASSES)
        if supported.any():
            label_col = c
            break

    if label_col is None:
        available = {
            c: sorted(df[c].dropna().astype(str).unique().tolist())[:20]
            for c in candidate_label_cols
        }
        raise ValueError(
            "No encontré una columna con las etiquetas finales "
            "NO_SRB/II/III/IV. Para evaluar la cascada completa, el labels.csv "
            "del dataset balanceado debe conservar la clase original de cada SRB. "
            f"Columnas/valores encontrados: {available}"
        )

    print(f"[INFO] Columna usada como ground truth final: {label_col}")
    if "image_path" not in df.columns:
        raise ValueError("Falta image_path en el CSV.")

    effective_mask = mask_column
    if effective_mask not in df.columns:
        if "mask_path_used" in df.columns:
            effective_mask = "mask_path_used"
            print("[WARN] Se usará mask_path_used.")
        else:
            raise ValueError(f"Falta {mask_column} y mask_path_used.")

    df["true_label"] = df[label_col].map(canonicalize_label)
    df = df[df["true_label"].isin(FINAL_CLASSES)].copy()
    df["image_path"] = df["image_path"].astype(str).map(lambda x: resolve_path(x, dataset_root))
    df["mask_path_used"] = df[effective_mask].astype(str).map(lambda x: resolve_path(x, dataset_root))

    ok_img = df["image_path"].map(lambda x: Path(x).exists())
    ok_mask = df["mask_path_used"].map(lambda x: Path(x).exists())
    missing = int((~ok_img | ~ok_mask).sum())
    if missing:
        print(f"[WARN] Se excluirán {missing} filas sin imagen/máscara válida.")
        df = df[ok_img & ok_mask].copy()

    if df.empty:
        raise ValueError("No quedan muestras válidas.")

    df = df.reset_index(drop=True)
    print("\n[INFO] Clases reales:")
    print(df["true_label"].value_counts().reindex(FINAL_CLASSES, fill_value=0).to_string())
    return df


def preprocess_one(image_path: tf.Tensor, mask_path: tf.Tensor, image_size: int) -> tf.Tensor:
    image = tf.image.decode_png(tf.io.read_file(image_path), channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32) * 255.0
    mask = tf.image.decode_png(tf.io.read_file(mask_path), channels=1)
    mask = tf.image.convert_image_dtype(mask, tf.float32)

    image = tf.image.resize(image, (image_size, image_size), method="bilinear", antialias=True)
    mask = tf.image.resize(mask, (image_size, image_size), method="nearest")
    mask = tf.where(mask > 0.5, 1.0, 0.0)
    mask_rgb = tf.repeat(mask, repeats=3, axis=-1)

    image = tf.cast(image, tf.float32) * mask_rgb
    image = preprocess_input(image)
    image = tf.cast(image, tf.float32) * mask_rgb
    return image


def make_ds(df: pd.DataFrame, image_size: int, batch_size: int) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((
        df["image_path"].to_numpy(dtype=str),
        df["mask_path_used"].to_numpy(dtype=str),
    ))
    ds = ds.map(lambda x, m: preprocess_one(x, m, image_size), num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size, drop_remainder=False).prefetch(AUTOTUNE)


def predict(model: keras.Model, df: pd.DataFrame, image_size: int, batch_size: int, name: str) -> np.ndarray:
    if df.empty:
        return np.array([], dtype=np.float32)
    print(f"[INFO] {name}: {len(df)} muestras")
    p = model.predict(make_ds(df, image_size, batch_size), verbose=1).reshape(-1)
    if len(p) != len(df):
        raise RuntimeError(f"{name}: predicciones={len(p)}, filas={len(df)}")
    return p.astype(np.float32)


def run_cascade(
    df: pd.DataFrame,
    model1: keras.Model,
    model2: keras.Model,
    model3: keras.Model,
    thr1: float,
    thr2: float,
    thr3: float,
    image_size: int,
    batch_size: int,
) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    for col in ["prob_M1_SRB", "prob_M2_TYPE_III", "prob_M3_TYPE_IV"]:
        out[col] = np.nan
    for col in ["decision_M1", "decision_M2", "decision_M3", "cascade_path", "final_prediction"]:
        out[col] = ""

    # M1: positive = SRB
    p1 = predict(model1, out, image_size, batch_size, "M1 SRB vs NO_SRB")
    out["prob_M1_SRB"] = p1
    is_srb = p1 >= thr1
    out.loc[~is_srb, ["decision_M1", "final_prediction", "cascade_path"]] = ["NO_SRB", "NO_SRB", "M1->NO_SRB"]
    out.loc[is_srb, "decision_M1"] = "SRB"

    # M2: positive = TYPE III
    idx_m2 = np.where(is_srb)[0]
    if len(idx_m2):
        p2 = predict(model2, out.iloc[idx_m2], image_size, batch_size, "M2 TYPE III vs OTHER")
        out.loc[idx_m2, "prob_M2_TYPE_III"] = p2
        is_iii = p2 >= thr2
        idx_iii = idx_m2[is_iii]
        idx_other = idx_m2[~is_iii]
        out.loc[idx_iii, ["decision_M2", "final_prediction", "cascade_path"]] = ["TYPE_III", "III", "M1->M2->III"]
        out.loc[idx_other, "decision_M2"] = "OTHER_TYPES"

        # M3: positive = TYPE IV
        if len(idx_other):
            p3 = predict(model3, out.iloc[idx_other], image_size, batch_size, "M3 TYPE II vs TYPE IV")
            out.loc[idx_other, "prob_M3_TYPE_IV"] = p3
            is_iv = p3 >= thr3
            idx_iv = idx_other[is_iv]
            idx_ii = idx_other[~is_iv]
            out.loc[idx_iv, ["decision_M3", "final_prediction", "cascade_path"]] = ["TYPE_IV", "IV", "M1->M2->M3->IV"]
            out.loc[idx_ii, ["decision_M3", "final_prediction", "cascade_path"]] = ["TYPE_II", "II", "M1->M2->M3->II"]

    if out["final_prediction"].eq("").any():
        raise RuntimeError("Hay filas sin predicción final.")
    out["is_correct"] = out["final_prediction"].eq(out["true_label"])
    return out


def evaluate(pred: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    y_true = pred["true_label"].to_numpy()
    y_pred = pred["final_prediction"].to_numpy()
    cm = confusion_matrix(y_true, y_pred, labels=FINAL_CLASSES)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=FINAL_CLASSES, zero_division=0
    )

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=FINAL_CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=FINAL_CLASSES, average="weighted", zero_division=0)),
    }

    per_class = []
    total = int(cm.sum())
    for i, cls in enumerate(FINAL_CLASSES):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - tp - fn - fp)
        fnr = fn / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        metrics.update({
            f"precision_{cls}": float(precision[i]),
            f"recall_{cls}": float(recall[i]),
            f"f1_{cls}": float(f1[i]),
            f"fnr_{cls}": float(fnr),
            f"fpr_{cls}": float(fpr),
            f"support_{cls}": int(support[i]),
        })
        per_class.append({
            "class": cls, "support": int(support[i]),
            "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
            "FNR": float(fnr), "FPR": float(fpr), "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        })

    pd.DataFrame(per_class).to_csv(output_dir / "cascade_per_class_metrics.csv", index=False)
    pd.DataFrame(classification_report(
        y_true, y_pred, labels=FINAL_CLASSES, target_names=FINAL_CLASSES,
        output_dict=True, zero_division=0
    )).T.to_csv(output_dir / "cascade_classification_report.csv")

    cm_df = pd.DataFrame(cm, index=FINAL_CLASSES, columns=FINAL_CLASSES)
    cm_df.index.name = "actual"
    cm_df.columns.name = "predicted"
    cm_df.to_csv(output_dir / "cascade_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm)
    ax.set_title("Cascada completa")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(np.arange(len(FINAL_CLASSES)))
    ax.set_yticks(np.arange(len(FINAL_CLASSES)))
    ax.set_xticklabels(FINAL_CLASSES)
    ax.set_yticklabels(FINAL_CLASSES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "cascade_confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Breakdown por clase real y ruta de salida.
    rows = []
    for cls in FINAL_CLASSES:
        sub = pred[pred["true_label"].eq(cls)]
        if sub.empty:
            continue
        rows.append({
            "true_label": cls,
            "support": int(len(sub)),
            "M1_to_NO_SRB": int(sub["cascade_path"].eq("M1->NO_SRB").sum()),
            "M2_to_III": int(sub["cascade_path"].eq("M1->M2->III").sum()),
            "M3_to_II": int(sub["cascade_path"].eq("M1->M2->M3->II").sum()),
            "M3_to_IV": int(sub["cascade_path"].eq("M1->M2->M3->IV").sum()),
            "correct": int(sub["is_correct"].sum()),
            "final_recall": float(sub["is_correct"].mean()),
        })
    pd.DataFrame(rows).to_csv(output_dir / "cascade_routing_by_true_class.csv", index=False)

    if "station" in pred.columns:
        station_rows = []
        for (station, cls), sub in pred.groupby(["station", "true_label"], dropna=False):
            station_rows.append({
                "station": station, "true_label": cls, "support": int(len(sub)),
                "correct": int(sub["is_correct"].sum()),
                "recall": float(sub["is_correct"].mean()),
                "pred_NO_SRB": int(sub["final_prediction"].eq("NO_SRB").sum()),
                "pred_II": int(sub["final_prediction"].eq("II").sum()),
                "pred_III": int(sub["final_prediction"].eq("III").sum()),
                "pred_IV": int(sub["final_prediction"].eq("IV").sum()),
            })
        pd.DataFrame(station_rows).to_csv(output_dir / "cascade_breakdown_by_station.csv", index=False)

    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Ejecuta la cascada completa M1 -> M2 -> M3")
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    ap.add_argument("--input-csv", type=Path, default=None,
                    help="CSV de evaluación. Si se omite, usa dataset_root/labels.csv.")
    ap.add_argument("--mask-column", type=str, default="mask_path")
    ap.add_argument("--model1", type=Path, default=DEFAULT_MODEL1)
    ap.add_argument("--model2", type=Path, default=DEFAULT_MODEL2)
    ap.add_argument("--model3", type=Path, default=DEFAULT_MODEL3)
    ap.add_argument("--threshold-m1", type=float, default=0.42)
    ap.add_argument("--threshold-m2", type=float, default=0.50)
    ap.add_argument("--threshold-m3", type=float, default=0.48)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--mixed-precision", action="store_true")
    args = ap.parse_args()

    for name, value in [("M1", args.threshold_m1), ("M2", args.threshold_m2), ("M3", args.threshold_m3)]:
        if not 0.0 < value < 1.0:
            raise ValueError(f"Threshold {name} debe estar entre 0 y 1")

    dataset_root = args.dataset_root.expanduser().resolve()
    input_csv = args.input_csv.expanduser().resolve() if args.input_csv else None
    output_dir = args.output_dir.expanduser().resolve()
    model_paths = [args.model1.expanduser().resolve(), args.model2.expanduser().resolve(), args.model3.expanduser().resolve()]
    for i, p in enumerate(model_paths, start=1):
        if not p.exists():
            raise FileNotFoundError(f"No existe Modelo {i}: {p}")

    ensure_dir(output_dir)
    configure_gpu()
    if args.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")
        print("[INFO] Mixed precision activado")

    df = load_evaluation_df(dataset_root, input_csv, args.mask_column)
    if input_csv is None:
        print("\n[WARN] Se está evaluando labels.csv completo. No use estas métricas como resultado final si incluye datos vistos durante desarrollo.")

    print("\n[INFO] Cargando modelos con compile=False...")
    m1 = keras.models.load_model(model_paths[0], compile=False)
    m2 = keras.models.load_model(model_paths[1], compile=False)
    m3 = keras.models.load_model(model_paths[2], compile=False)

    print(f"[INFO] Thresholds: M1={args.threshold_m1}, M2={args.threshold_m2}, M3={args.threshold_m3}")
    start = time.monotonic()
    pred = run_cascade(df, m1, m2, m3, args.threshold_m1, args.threshold_m2, args.threshold_m3, args.image_size, args.batch_size)
    elapsed = time.monotonic() - start

    pred.to_csv(output_dir / "cascade_predictions.csv", index=False)
    metrics = evaluate(pred, output_dir)
    metrics.update({
        "n_samples": int(len(pred)),
        "inference_seconds": float(elapsed),
        "threshold_M1_SRB": float(args.threshold_m1),
        "threshold_M2_TYPE_III": float(args.threshold_m2),
        "threshold_M3_TYPE_IV": float(args.threshold_m3),
        "model1_path": str(model_paths[0]),
        "model2_path": str(model_paths[1]),
        "model3_path": str(model_paths[2]),
        "input_csv": str(input_csv if input_csv else dataset_root / "labels.csv"),
    })
    write_json(output_dir / "cascade_metrics.json", metrics)

    routing = {
        "n_total": int(len(pred)),
        "n_M1_NO_SRB": int(pred["cascade_path"].eq("M1->NO_SRB").sum()),
        "n_M2_III": int(pred["cascade_path"].eq("M1->M2->III").sum()),
        "n_M3_II": int(pred["cascade_path"].eq("M1->M2->M3->II").sum()),
        "n_M3_IV": int(pred["cascade_path"].eq("M1->M2->M3->IV").sum()),
    }
    write_json(output_dir / "cascade_routing_summary.json", routing)
    write_json(output_dir / "cascade_config.json", {
        "dataset_root": str(dataset_root),
        "input_csv": str(input_csv) if input_csv else None,
        "model1": str(model_paths[0]), "model2": str(model_paths[1]), "model3": str(model_paths[2]),
        "threshold_m1": args.threshold_m1, "threshold_m2": args.threshold_m2, "threshold_m3": args.threshold_m3,
        "image_size": args.image_size, "batch_size": args.batch_size,
        "output_dir": str(output_dir),
    })

    print("\n" + "=" * 72)
    print("RESULTADO CASCADA COMPLETA")
    print("=" * 72)
    print(f"N muestras:          {len(pred)}")
    print(f"Accuracy:            {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy:   {metrics['balanced_accuracy']:.4f}")
    print(f"Macro-F1:            {metrics['macro_f1']:.4f}")
    print(f"Weighted-F1:         {metrics['weighted_f1']:.4f}")
    print("\nRecall / FNR / FPR por clase:")
    for cls in FINAL_CLASSES:
        print(f"  {cls:6s} recall={metrics[f'recall_{cls}']:.4f}  FNR={metrics[f'fnr_{cls}']:.4f}  FPR={metrics[f'fpr_{cls}']:.4f}")
    print(f"\nTiempo inferencia: {elapsed:.2f} s")
    print(f"Resultados: {output_dir}")


if __name__ == "__main__":
    main()
