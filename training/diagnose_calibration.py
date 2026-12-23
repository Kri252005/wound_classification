r"""Audit a saved six-class wound classifier without changing its weights.

Expected dataset layout::

    dataset_root/train/<class>/*
    dataset_root/val/<class>/*
    dataset_root/test/<class>/*

Validation is split by class into calibration and threshold-selection subsets.
The test split is used only for final reporting, never for fitting temperature
or choosing a rejection threshold.

Example (PowerShell)::

    .\.venv\Scripts\python.exe training\diagnose_calibration.py `
      --data-root C:\path\to\Wound_dataset_split `
      --model-dir backend\m_model `
      --output-dir training\diagnostics
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from tensorflow import keras


EXPECTED_CLASSES = [
    "Abrasions",
    "Bruises",
    "Burns",
    "Cut",
    "Laceration",
    "Stab_wound",
]
THRESHOLD_GRID = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("backend/m_model"))
    parser.add_argument("--detector-dir", type=Path, default=Path("backend/model"))
    parser.add_argument("--detector-threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("training/diagnostics"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--calibration-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--error-confidence", type=float, default=0.90)
    parser.add_argument(
        "--target-selective-accuracy",
        type=float,
        default=None,
        help="Optional minimum validation accuracy among accepted predictions.",
    )
    return parser.parse_args()


def load_split(root: Path, split: str, source_classes: list[str], args: argparse.Namespace):
    directory = root / split
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing split directory: {directory}")
    dataset = keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        class_names=source_classes,
        image_size=(args.image_size, args.image_size),
        interpolation="bilinear",
        batch_size=args.batch_size,
        shuffle=False,
    )
    return dataset, list(dataset.file_paths)


def load_model(model_dir: Path, output_count: int = 6) -> keras.Model:
    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.weights.h5"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Expected config.json and model.weights.h5 in {model_dir}")
    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    model = keras.models.model_from_json(json.dumps(model_config))
    model.load_weights(weights_path)
    if model.output_shape[-1] != output_count:
        raise ValueError(f"Expected {output_count} outputs; model has shape {model.output_shape}")
    return model


def head_summary(model: keras.Model) -> list[dict[str, Any]]:
    result = []
    for layer in model.layers:
        if isinstance(layer, (keras.layers.GlobalAveragePooling2D,
                              keras.layers.BatchNormalization,
                              keras.layers.Dense,
                              keras.layers.Dropout)):
            result.append({
                "name": layer.name,
                "type": layer.__class__.__name__,
                "units": getattr(layer, "units", None),
                "activation": getattr(getattr(layer, "activation", None), "__name__", None),
                "output_shape": [None if d is None else int(d) for d in layer.output.shape],
            })
    return result


def audit_split_overlap(root: Path) -> dict[str, Any]:
    """Find exact and perceptual-hash-near duplicates across split boundaries."""
    records: dict[str, list[dict[str, Any]]] = {}
    extensions = {".jpg", ".jpeg", ".png"}
    for split in ("train", "val", "test"):
        records[split] = []
        for path in sorted((root / split).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as image:
                gray = np.asarray(
                    image.convert("L").resize((9, 8), Image.Resampling.BILINEAR),
                    dtype=np.int16,
                )
            bits = (gray[:, 1:] > gray[:, :-1]).reshape(-1)
            dhash = sum(int(bit) << i for i, bit in enumerate(bits))
            records[split].append({"path": str(path), "sha256": digest, "dhash": dhash})

    pairs = []
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        exact = []
        near = []
        right_by_hash: dict[str, list[dict[str, Any]]] = {}
        for record in records[right]:
            right_by_hash.setdefault(record["sha256"], []).append(record)
        for a in records[left]:
            for b in right_by_hash.get(a["sha256"], []):
                exact.append({"left": a["path"], "right": b["path"]})
            for b in records[right]:
                distance = (a["dhash"] ^ b["dhash"]).bit_count()
                if distance <= 3:
                    near.append({"left": a["path"], "right": b["path"], "dhash_distance": distance})
        pairs.append({
            "split_pair": f"{left}-{right}",
            "exact_duplicate_count": len(exact),
            "exact_duplicates": exact,
            "dhash_distance_le_3_candidate_count": len(near),
            "near_duplicate_candidates": near,
        })
    return {"method": "SHA-256 exact match plus 64-bit difference hash Hamming distance <= 3",
            "note": "Perceptual-hash matches are candidates; manually inspect before labeling as leakage.",
            "pairs": pairs}


def predict_logits(model: keras.Model, dataset) -> tuple[np.ndarray, np.ndarray]:
    final = model.layers[-1]
    if not isinstance(final, keras.layers.Dense) or final.units != len(EXPECTED_CLASSES):
        raise ValueError("Expected the final layer to be a six-unit Dense layer")
    if getattr(final.activation, "__name__", "") != "softmax":
        raise ValueError("Expected a softmax output layer")

    feature_model = keras.Model(model.inputs, final.input)
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for images, labels in dataset:
        features = feature_model([images], training=False)
        logits = tf.linalg.matmul(features, final.kernel)
        if final.use_bias:
            logits = tf.nn.bias_add(logits, final.bias)
        logits_list.append(logits.numpy().astype(np.float64))
        labels_list.append(labels.numpy().astype(np.int64))
    return np.concatenate(logits_list), np.concatenate(labels_list)


def predict_backend_path(
    classifier: keras.Model,
    detector: keras.Model,
    paths: list[str],
    image_size: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run the actual backend Pillow resize path, then both loaded models."""
    final = classifier.layers[-1]
    feature_model = keras.Model(classifier.inputs, final.input)
    logits_list: list[np.ndarray] = []
    detector_list: list[np.ndarray] = []
    pixel_mae: list[float] = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        images = []
        for path in batch_paths:
            with Image.open(path) as image:
                resized = image.convert("RGB").resize(
                    (image_size, image_size), Image.Resampling.BILINEAR
                )
                pillow_array = np.asarray(resized, dtype=np.float32)
                images.append(pillow_array)
            decoded = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            tf_resized = tf.image.resize(decoded, (image_size, image_size), method="bilinear").numpy()
            pixel_mae.append(float(np.abs(tf_resized - pillow_array).mean()))
        batch = np.stack(images)
        features = feature_model([batch], training=False)
        logits = tf.linalg.matmul(features, final.kernel)
        if final.use_bias:
            logits = tf.nn.bias_add(logits, final.bias)
        logits_list.append(logits.numpy().astype(np.float64))
        detector_list.append(detector(batch, training=False).numpy().reshape(-1).astype(np.float64))
    return np.concatenate(logits_list), np.concatenate(detector_list), float(np.mean(pixel_mae)) if pixel_mae else 0.0


def split_validation(labels: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("--calibration-fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    calibration: list[int] = []
    policy: list[int] = []
    for class_index in range(len(EXPECTED_CLASSES)):
        indices = np.flatnonzero(labels == class_index)
        if len(indices) < 2:
            raise ValueError(
                f"Validation class {EXPECTED_CLASSES[class_index]} has fewer than 2 images; "
                "cannot separate temperature fitting from threshold selection."
            )
        rng.shuffle(indices)
        cut = min(max(int(round(len(indices) * fraction)), 1), len(indices) - 1)
        calibration.extend(indices[:cut].tolist())
        policy.extend(indices[cut:].tolist())
    return np.asarray(calibration, dtype=np.int64), np.asarray(policy, dtype=np.int64)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit one positive scalar on validation logits only; do not update model weights."""
    x = tf.constant(logits, dtype=tf.float64)
    y = tf.constant(labels, dtype=tf.int32)
    log_temperature = tf.Variable(0.0, dtype=tf.float64)
    optimizer = keras.optimizers.Adam(learning_rate=0.03)
    for _ in range(800):
        with tf.GradientTape() as tape:
            temperature = tf.exp(log_temperature)
            loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=x / temperature)
            )
        gradient = tape.gradient(loss, [log_temperature])
        optimizer.apply_gradients(zip(gradient, [log_temperature]))
        log_temperature.assign(tf.clip_by_value(log_temperature, -4.0, 4.0))
    return float(tf.exp(log_temperature).numpy())


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    matrix = np.zeros((len(EXPECTED_CLASSES), len(EXPECTED_CLASSES)), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix.tolist()


def class_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float | int]]:
    report: dict[str, dict[str, float | int]] = {}
    for i, name in enumerate(EXPECTED_CLASSES):
        tp = int(np.sum((y_true == i) & (y_pred == i)))
        support = int(np.sum(y_true == i))
        predicted = int(np.sum(y_pred == i))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[name] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return report


def metrics(logits: np.ndarray, labels: np.ndarray, temperature: float, bins: int) -> dict[str, Any]:
    known = labels >= 0
    logits = logits[known]
    labels = labels[known]
    if len(labels) == 0:
        raise ValueError("No in-scope six-class images available for classification metrics")
    probs = probabilities(logits, temperature)
    pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = pred == labels
    one_hot = np.eye(len(EXPECTED_CLASSES), dtype=np.float64)[labels]
    nll = -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-15, 1.0)).mean()
    brier = np.square(probs - one_hot).sum(axis=1).mean()
    ece = 0.0
    reliability = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        if index == bins - 1:
            mask = (confidence >= edges[index]) & (confidence <= edges[index + 1])
        else:
            mask = (confidence >= edges[index]) & (confidence < edges[index + 1])
        count = int(mask.sum())
        if count:
            mean_conf = float(confidence[mask].mean())
            accuracy = float(correct[mask].mean())
            ece += count / len(labels) * abs(accuracy - mean_conf)
        else:
            mean_conf = None
            accuracy = None
        reliability.append({"lower": float(edges[index]), "upper": float(edges[index + 1]),
                            "count": count, "mean_confidence": mean_conf, "accuracy": accuracy})
    return {
        "accuracy": float(correct.mean()),
        "ece": float(ece),
        "brier_multiclass_sum": float(brier),
        "nll": float(nll),
        "mean_confidence_correct": float(confidence[correct].mean()) if correct.any() else None,
        "mean_confidence_incorrect": float(confidence[~correct].mean()) if (~correct).any() else None,
        "median_confidence_correct": float(np.median(confidence[correct])) if correct.any() else None,
        "median_confidence_incorrect": float(np.median(confidence[~correct])) if (~correct).any() else None,
        "confusion_matrix": confusion_matrix(labels, pred),
        "per_class": class_report(labels, pred),
        "reliability_bins": reliability,
        "predictions": pred,
        "probabilities": probs,
        "confidence": confidence,
        "correct": correct,
    }


def threshold_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: list[float],
    eligible: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == y_true
    rows = []
    for threshold in thresholds:
        accepted = conf >= threshold
        if eligible is not None:
            accepted &= eligible
        count = int(accepted.sum())
        unknown = y_true < 0
        unknown_count = int(unknown.sum())
        accepted_unknown = int(np.sum(accepted & unknown))
        rows.append({
            "threshold": float(threshold),
            "coverage": float(accepted.mean()),
            "accepted_count": count,
            "accepted_accuracy": float(correct[accepted].mean()) if count else None,
            "accepted_error_rate": float((~correct[accepted]).mean()) if count else None,
            "unknown_count": unknown_count,
            "accepted_unknown_count": accepted_unknown,
            "unknown_rejection_rate": float(1.0 - accepted_unknown / unknown_count) if unknown_count else None,
        })
    return rows


def choose_threshold(rows: list[dict[str, Any]], target_accuracy: float | None) -> float | None:
    if target_accuracy is None:
        return None
    candidates = [r for r in rows if r["accepted_accuracy"] is not None and
                  r["accepted_accuracy"] >= target_accuracy and r["accepted_count"] > 0]
    if not candidates:
        return None
    return float(max(candidates, key=lambda r: r["coverage"])["threshold"])


def write_reliability_diagram(path: Path, before: list[dict[str, Any]], after: list[dict[str, Any]]) -> None:
    width, height = 820, 430
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    x0, y0, side = 65, 345, 300
    colors = ((45, 105, 190), (220, 105, 35))
    draw.line((x0, y0 - side, x0 + side, y0 - side), fill=(220, 220, 220), width=1)
    draw.line((x0, y0, x0 + side, y0), fill="black", width=2)
    draw.line((x0, y0, x0, y0 - side), fill="black", width=2)
    draw.line((x0, y0, x0 + side, y0 - side), fill=(150, 150, 150), width=2)
    draw.text((x0, 18), "Reliability diagram (diagonal = calibrated)", fill="black", font=font)
    draw.text((x0 + 95, y0 + 20), "Mean confidence", fill="black", font=font)
    draw.text((8, y0 - side // 2), "Accuracy", fill="black", font=font)
    for series, color, label, yoff in ((before, colors[0], "Original", 0),
                                       (after, colors[1], "Temperature scaled", 20)):
        points = []
        for bucket in series:
            if bucket["count"] and bucket["mean_confidence"] is not None:
                x = x0 + int(bucket["mean_confidence"] * side)
                y = y0 - int(bucket["accuracy"] * side)
                points.append((x, y))
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        draw.text((430, 70 + yoff), f"{label}", fill=color, font=font)
    draw.text((430, 125), "Bin counts are in report.json", fill="black", font=font)
    image.save(path)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model_dir)
    detector = load_model(args.detector_dir, output_count=1)

    train_dir = args.data_root / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Missing training split: {train_dir}")
    source_classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    missing = sorted(set(EXPECTED_CLASSES) - set(source_classes))
    if missing:
        raise ValueError(f"Dataset is missing model classes: {missing}; found {source_classes}")
    out_of_scope_classes = sorted(set(source_classes) - set(EXPECTED_CLASSES))
    if out_of_scope_classes:
        print(f"Out-of-scope dataset folders (not classifier outputs): {out_of_scope_classes}")
    if out_of_scope_classes:
        raise ValueError(f"Unexpected non-class folders in the six-class evaluation: {out_of_scope_classes}")
    class_names = source_classes
    model_to_index = {name: index for index, name in enumerate(EXPECTED_CLASSES)}
    split_overlap = audit_split_overlap(args.data_root)
    with (args.output_dir / "split_overlap_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split_pair", "dhash_distance", "left", "right"])
        writer.writeheader()
        for split_result in split_overlap["pairs"]:
            for pair in split_result["near_duplicate_candidates"]:
                writer.writerow({"split_pair": split_result["split_pair"], **pair})

    datasets = {}
    paths = {}
    logits = {}
    labels = {}
    source_labels = {}
    for split in ("train", "val", "test"):
        datasets[split], paths[split] = load_split(args.data_root, split, source_classes, args)
        logits[split], source_labels[split] = predict_logits(model, datasets[split])
        labels[split] = np.asarray([
            model_to_index.get(source_classes[int(label)], -1)
            for label in source_labels[split]
        ], dtype=np.int64)

    backend_logits = {}
    detector_scores = {}
    resize_mae = {}
    for split in ("val", "test"):
        backend_logits[split], detector_scores[split], resize_mae[split] = predict_backend_path(
            model, detector, paths[split], args.image_size, args.batch_size
        )

    validation_known_indices = np.flatnonzero(labels["val"] >= 0)
    calibration_local, policy_local = split_validation(
        labels["val"][validation_known_indices], args.calibration_fraction, args.seed
    )
    calibration_idx = validation_known_indices[calibration_local]
    policy_known_idx = validation_known_indices[policy_local]
    policy_ood_idx = np.flatnonzero(labels["val"] < 0)
    policy_idx = np.concatenate((policy_known_idx, policy_ood_idx))
    calibration_idx = calibration_idx[detector_scores["val"][calibration_idx] >= args.detector_threshold]
    if not len(calibration_idx):
        raise ValueError("The binary detector rejected every calibration-subset image")
    temperature = fit_temperature(backend_logits["val"][calibration_idx], labels["val"][calibration_idx])
    val_policy_original_probs = probabilities(backend_logits["val"][policy_idx], 1.0)
    val_policy_probs = probabilities(backend_logits["val"][policy_idx], temperature)
    val_policy_eligible = detector_scores["val"][policy_idx] >= args.detector_threshold
    validation_threshold_original_rows = threshold_curve(
        labels["val"][policy_idx], val_policy_original_probs, THRESHOLD_GRID, val_policy_eligible
    )
    validation_threshold_rows = threshold_curve(
        labels["val"][policy_idx], val_policy_probs, THRESHOLD_GRID, val_policy_eligible
    )
    selected_threshold = choose_threshold(validation_threshold_rows, args.target_selective_accuracy)

    # The untouched test set is evaluated only after temperature and any optional
    # rejection threshold have been fixed from validation data.
    test_tf_before = metrics(logits["test"], labels["test"], 1.0, args.ece_bins)
    train_metrics = metrics(logits["train"], labels["train"], 1.0, args.ece_bins)
    val_metrics = metrics(logits["val"], labels["val"], 1.0, args.ece_bins)
    test_eligible = detector_scores["test"] >= args.detector_threshold
    accepted_test_indices = np.flatnonzero(test_eligible)
    test_before = metrics(backend_logits["test"][accepted_test_indices], labels["test"][accepted_test_indices], 1.0, args.ece_bins)
    test_after = metrics(backend_logits["test"][accepted_test_indices], labels["test"][accepted_test_indices], temperature, args.ece_bins)
    test_backend_probs = probabilities(backend_logits["test"], 1.0)
    test_scaled_backend_probs = probabilities(backend_logits["test"], temperature)
    test_threshold_original_rows = threshold_curve(
        labels["test"], test_backend_probs, THRESHOLD_GRID, test_eligible
    )
    test_threshold_rows = threshold_curve(
        labels["test"], test_scaled_backend_probs, THRESHOLD_GRID, test_eligible
    )
    if selected_threshold is not None:
        test_threshold_rows.append(threshold_curve(
            labels["test"], test_scaled_backend_probs, [selected_threshold], test_eligible
        )[0])

    test_pred_all = test_backend_probs.argmax(axis=1)
    test_e2e_pred = np.where(test_eligible, test_pred_all, len(EXPECTED_CLASSES))
    e2e_matrix = np.zeros((len(EXPECTED_CLASSES), len(EXPECTED_CLASSES) + 1), dtype=np.int64)
    np.add.at(e2e_matrix, (labels["test"], test_e2e_pred), 1)
    e2e_correct = test_eligible & (test_pred_all == labels["test"])
    backend_prediction_changes = int(np.sum(
        logits["test"].argmax(axis=1) != test_backend_probs.argmax(axis=1)
    ))
    confidence_delta = np.abs(
        probabilities(logits["test"], 1.0).max(axis=1) - test_backend_probs.max(axis=1)
    )

    errors = []
    for accepted_position, i in enumerate(accepted_test_indices):
        true_id = labels["test"][i]
        pred_id = test_before["predictions"][accepted_position]
        original_conf = test_before["confidence"][accepted_position]
        calibrated_conf = test_after["confidence"][accepted_position]
        if true_id != pred_id and original_conf >= args.error_confidence:
            row = {
                "path": paths["test"][i],
                "true_class": class_names[int(true_id)],
                "predicted_class": class_names[int(pred_id)],
                "original_confidence": float(original_conf),
                "confidence_after_temperature": float(calibrated_conf),
                "detector_wound_score": float(detector_scores["test"][i]),
                "top_two": [{
                    "class": class_names[int(j)],
                    "probability": float(test_after["probabilities"][accepted_position, j]),
                } for j in np.argsort(test_after["probabilities"][accepted_position])[-2:][::-1]],
            }
            errors.append(row)
    errors.sort(key=lambda row: row["original_confidence"], reverse=True)
    error_dir = args.output_dir / "high_confidence_test_errors"
    error_dir.mkdir(exist_ok=True)
    with (args.output_dir / "high_confidence_test_errors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "true_class", "predicted_class", "original_confidence", "confidence_after_temperature", "detector_wound_score", "top_two", "copied_to"])
        writer.writeheader()
        for row in errors:
            source = Path(row["path"])
            safe_name = f"{len(list(error_dir.iterdir())):04d}_{row['true_class']}_as_{row['predicted_class']}_{source.name}"
            destination = error_dir / safe_name
            shutil.copy2(source, destination)
            row["copied_to"] = str(destination)
            writer.writerow({**row, "top_two": json.dumps(row["top_two"])})

    report = {
        "model_dir": str(args.model_dir.resolve()),
        "detector_dir": str(args.detector_dir.resolve()),
        "dataset_root": str(args.data_root.resolve()),
        "class_order": class_names,
        "split_overlap_audit": split_overlap,
        "model_input_shape": [None if d is None else int(d) for d in model.input_shape],
        "model_output_shape": [None if d is None else int(d) for d in model.output_shape],
        "loaded_head": head_summary(model),
        "pasted_head_expected": ["GlobalAveragePooling2D", "BatchNormalization(1664)",
                                 "Dense(128,relu)", "Dropout(0.3)", "Dense(6,softmax)"],
        "temperature": temperature,
        "temperature_fit_count": int(len(calibration_idx)),
        "threshold_selection_count": int(len(policy_idx)),
        "temperature_fit_subset": "validation only",
        "threshold_selection_subset": "separate validation subset only",
        "selected_threshold": selected_threshold,
        "stage1_detector_threshold": args.detector_threshold,
        "preprocessing_comparison": {
            "method": "TensorFlow bilinear directory-loader resize vs backend Pillow bilinear resize",
            "test_mean_pixel_absolute_difference_0_to_255": resize_mae["test"],
            "validation_mean_pixel_absolute_difference_0_to_255": resize_mae["val"],
            "test_top1_predictions_changed": backend_prediction_changes,
            "test_mean_absolute_top1_score_difference": float(confidence_delta.mean()),
            "test_maximum_absolute_top1_score_difference": float(confidence_delta.max()),
        },
        "test_stage1_detector": {
            "images": int(len(test_eligible)),
            "passed_to_classifier": int(test_eligible.sum()),
            "rejected_as_not_wound": int((~test_eligible).sum()),
            "rejected_paths": [paths["test"][i] for i in np.flatnonzero(~test_eligible)],
            "note": "These test examples are all wound classes; this measures pass rate, not detector specificity.",
        },
        "test_two_stage_end_to_end": {
            "accuracy_counting_detector_rejections_as_errors": float(e2e_correct.mean()),
            "correct_count": int(e2e_correct.sum()),
            "sample_count": int(len(e2e_correct)),
            "stage2_coverage": float(test_eligible.mean()),
            "confusion_matrix_columns": class_names + ["Not a Wound / rejected"],
            "confusion_matrix": e2e_matrix.tolist(),
        },
        "test_stage2_metrics_conditioned_on_detector_pass": {
            "sample_count": int(len(accepted_test_indices)),
        },
        "ece_bins": args.ece_bins,
        "train_original": {k: v for k, v in train_metrics.items() if k not in {"predictions", "probabilities", "confidence", "correct"}},
        "validation_original": {k: v for k, v in val_metrics.items() if k not in {"predictions", "probabilities", "confidence", "correct"}},
        "test_original": {k: v for k, v in test_before.items() if k not in {"predictions", "probabilities", "confidence", "correct"}},
        "test_temperature_scaled": {k: v for k, v in test_after.items() if k not in {"predictions", "probabilities", "confidence", "correct"}},
        "test_training_loader_preprocessing_original": {
            k: v for k, v in test_tf_before.items() if k not in {"predictions", "probabilities", "confidence", "correct"}
        },
        "validation_policy_threshold_curve": validation_threshold_rows,
        "validation_policy_threshold_curve_original_scores": validation_threshold_original_rows,
        "validation_policy_threshold_curve_temperature_scaled": validation_threshold_rows,
        "test_threshold_report_only_original_scores": test_threshold_original_rows,
        "test_threshold_report_only": test_threshold_rows,
        "high_confidence_test_errors_original_score_at_least_threshold": errors,
        "definitions": {
            "ece": "15-bin default-weighted absolute gap between bin accuracy and mean top-class confidence",
            "brier_multiclass_sum": "mean across images of sum_k (p_k - one_hot_k)^2; range 0 to 2",
            "nll": "mean negative log probability assigned to the true class",
            "accuracy": "top-1 accuracy; temperature scaling cannot change argmax, so it should remain unchanged",
        },
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_reliability_diagram(
        args.output_dir / "reliability_test.png",
        test_before["reliability_bins"],
        test_after["reliability_bins"],
    )
    print(json.dumps({
        "temperature": temperature,
        "selected_validation_threshold": selected_threshold,
        "train_accuracy": train_metrics["accuracy"],
        "validation_accuracy": val_metrics["accuracy"],
        "test_original": {k: test_before[k] for k in ("accuracy", "ece", "brier_multiclass_sum", "nll")},
        "test_temperature_scaled": {k: test_after[k] for k in ("accuracy", "ece", "brier_multiclass_sum", "nll")},
        "test_two_stage_end_to_end_accuracy": float(e2e_correct.mean()),
        "test_detector_rejections": int((~test_eligible).sum()),
        "test_pil_vs_tensorflow_top1_changes": backend_prediction_changes,
        "high_confidence_misclassified_test_images": len(errors),
        "report": str(args.output_dir / "report.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
