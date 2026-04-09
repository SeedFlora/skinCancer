from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from train_segmentation import (
    LesionSegmentationDataset,
    Sample,
    build_loss,
    build_model,
    build_transform,
    resolve_device,
)


class BinaryMaskMeter:
    def __init__(self) -> None:
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0

    def update(self, predictions: np.ndarray, targets: np.ndarray) -> None:
        predictions = predictions.astype(bool)
        targets = targets.astype(bool)
        self.tp += np.logical_and(predictions, targets).sum()
        self.fp += np.logical_and(predictions, np.logical_not(targets)).sum()
        self.fn += np.logical_and(np.logical_not(predictions), targets).sum()
        self.tn += np.logical_and(np.logical_not(predictions), np.logical_not(targets)).sum()

    def compute(self) -> dict[str, float]:
        return metrics_from_counts(self.tp, self.fp, self.fn, self.tn)


def metrics_from_counts(tp: float, fp: float, fn: float, tn: float) -> dict[str, float]:
    eps = 1e-7
    lesion_iou = tp / (tp + fp + fn + eps)
    background_iou = tn / (tn + fp + fn + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    pixel_accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "miou": (lesion_iou + background_iou) / 2.0,
        "lesion_iou": lesion_iou,
        "background_iou": background_iou,
        "dice": dice,
        "pixel_accuracy": pixel_accuracy,
        "precision": precision,
        "recall": recall,
    }


def metrics_from_masks(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    target = target.astype(bool)
    prediction = prediction.astype(bool)
    tp = float(np.logical_and(prediction, target).sum())
    fp = float(np.logical_and(prediction, np.logical_not(target)).sum())
    fn = float(np.logical_and(np.logical_not(prediction), target).sum())
    tn = float(np.logical_and(np.logical_not(prediction), np.logical_not(target)).sum())
    return metrics_from_counts(tp, fp, fn, tn)


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_split_csv(path: Path) -> list[Sample]:
    samples: list[Sample] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            samples.append(
                Sample(
                    image_id=row["image_id"],
                    group=row["group"],
                    diagnosis=row.get("diagnosis", "unknown"),
                    image_path=Path(row["image_path"]),
                    mask_path=Path(row["mask_path"]),
                )
            )
    return samples


def enhance_binary_mask(
    mask: np.ndarray,
    open_kernel: int = 3,
    close_kernel: int = 7,
    keep_largest: bool = True,
    fill_holes: bool = True,
) -> np.ndarray:
    mask_uint8 = mask.astype("uint8") * 255
    if open_kernel > 1:
        kernel = np.ones((open_kernel, open_kernel), np.uint8)
        mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel, iterations=1)
    if close_kernel > 1:
        kernel = np.ones((close_kernel, close_kernel), np.uint8)
        mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel, iterations=1)
    if keep_largest:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask_uint8 = np.where(labels == largest_label, 255, 0).astype("uint8")
    if fill_holes:
        flood = mask_uint8.copy()
        h, w = flood.shape
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(flood, flood_mask, (0, 0), 255)
        holes = cv2.bitwise_not(flood)
        mask_uint8 = cv2.bitwise_or(mask_uint8, holes)
    return mask_uint8 > 0


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    output = image.copy().astype(np.float32)
    color_array = np.array(color, dtype=np.float32)
    output[mask] = output[mask] * 0.55 + color_array * 0.45
    return output.astype(np.uint8)


def probability_to_image(probability: np.ndarray) -> np.ndarray:
    return np.clip(probability * 255.0, 0, 255).astype(np.uint8)


def predict_probability_map(model: nn.Module, image_rgb: np.ndarray, image_size: int, device: torch.device) -> np.ndarray:
    transform = build_transform(image_size, train=False)
    augmented = transform(image=image_rgb)
    tensor = augmented["image"].astype("float32").transpose(2, 0, 1)
    tensor = torch.from_numpy(tensor)[None, ...].to(device)
    with torch.no_grad():
        probability = torch.sigmoid(model(tensor))[0, 0].detach().cpu().numpy()
    return cv2.resize(probability, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def choose_representative_samples(
    samples: list[Sample],
    sample_rows: list[dict[str, float | str]],
    count: int,
) -> list[Sample]:
    if count <= 0 or not samples or not sample_rows:
        return []
    sample_by_id = {sample.image_id: sample for sample in samples}
    sorted_rows = sorted(sample_rows, key=lambda row: float(row["raw_lesion_iou"]))
    positions = np.linspace(0, len(sorted_rows) - 1, num=min(count, len(sorted_rows)), dtype=int)
    selected_ids: list[str] = []
    for position in positions:
        image_id = str(sorted_rows[position]["image_id"])
        if image_id not in selected_ids:
            selected_ids.append(image_id)
    return [sample_by_id[image_id] for image_id in selected_ids if image_id in sample_by_id]


def search_best_threshold(
    samples: list[Sample],
    model: nn.Module,
    image_size: int,
    batch_size: int,
    num_workers: int,
    thresholds: list[float],
    metric_name: str,
    device: torch.device,
) -> tuple[float, list[dict[str, float | str]]]:
    dataset = LesionSegmentationDataset(samples, build_transform(image_size, train=False))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    meters = {threshold: BinaryMaskMeter() for threshold in thresholds}

    model.eval()
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="threshold search", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            probabilities = torch.sigmoid(model(images)).detach().cpu().numpy()[:, 0]
            targets = masks.detach().cpu().numpy()[:, 0] > 0.5

            for threshold, meter in meters.items():
                predictions = probabilities >= threshold
                meter.update(predictions, targets)

    rows: list[dict[str, float | str]] = []
    best_threshold = thresholds[0]
    best_value = float("-inf")
    best_distance = float("inf")

    for threshold in thresholds:
        metrics = meters[threshold].compute()
        value = float(metrics[metric_name])
        distance = abs(threshold - 0.5)
        rows.append(
            {
                "threshold": threshold,
                "miou": metrics["miou"],
                "lesion_iou": metrics["lesion_iou"],
                "dice": metrics["dice"],
                "pixel_accuracy": metrics["pixel_accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "selection_metric": metric_name,
                "selection_value": value,
            }
        )
        if value > best_value or (math.isclose(value, best_value) and distance < best_distance):
            best_threshold = threshold
            best_value = value
            best_distance = distance

    return best_threshold, rows


def save_sample_panel(
    sample: Sample,
    model: nn.Module,
    image_size: int,
    threshold: float,
    output_dir: Path,
    device: torch.device,
) -> None:
    import matplotlib.pyplot as plt

    image_bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
    mask_gray = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
    if image_bgr is None or mask_gray is None:
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    gt_mask = mask_gray > 0
    probability = predict_probability_map(model, image_rgb, image_size, device)
    raw_mask = probability >= threshold
    enhanced_mask = enhance_binary_mask(raw_mask)

    if gt_mask.shape[:2] != raw_mask.shape[:2]:
        gt_mask = cv2.resize(
            gt_mask.astype("uint8"),
            (raw_mask.shape[1], raw_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    raw_overlay = overlay_mask(image_rgb, raw_mask, (255, 70, 45))
    enhanced_overlay = overlay_mask(image_rgb, enhanced_mask, (0, 180, 255))

    fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=180)
    fig.suptitle(f"{sample.image_id} | {sample.diagnosis}", fontsize=12)
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title("Original")
    axes[0, 1].imshow(gt_mask, cmap="gray")
    axes[0, 1].set_title("Ground Truth")
    axes[0, 2].imshow(probability_to_image(probability), cmap="magma")
    axes[0, 2].set_title("Raw Probability")
    axes[1, 0].imshow(raw_mask, cmap="gray")
    axes[1, 0].set_title("Raw Mask")
    axes[1, 1].imshow(enhanced_mask, cmap="gray")
    axes[1, 1].set_title("Enhanced Mask")
    axes[1, 2].imshow(enhanced_overlay)
    axes[1, 2].set_title("Enhanced Overlay")
    for axis in axes.flat:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / f"{sample.image_id}_panel.png", bbox_inches="tight")
    plt.close(fig)

    single_row = np.concatenate(
        [
            image_rgb,
            overlay_mask(image_rgb, gt_mask, (0, 210, 0)),
            raw_overlay,
            enhanced_overlay,
        ],
        axis=1,
    )
    Image.fromarray(single_row).save(output_dir / f"{sample.image_id}_strip.png")


def save_enhancement_grid(
    samples: list[Sample],
    model: nn.Module,
    image_size: int,
    threshold: float,
    output_dir: Path,
    device: torch.device,
) -> None:
    if not samples:
        return

    import matplotlib.pyplot as plt

    rows = len(samples)
    fig, axes = plt.subplots(rows, 2, figsize=(8, 4 * rows), dpi=180)
    if rows == 1:
        axes = np.array([axes])
    fig.suptitle("Comparing the Prediction after enhancement", fontsize=14)

    for row_index, sample in enumerate(samples):
        image_bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        mask_gray = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
        if image_bgr is None or mask_gray is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        gt_mask = mask_gray > 0
        probability = predict_probability_map(model, image_rgb, image_size, device)
        enhanced_mask = enhance_binary_mask(probability >= threshold)
        if gt_mask.shape[:2] != enhanced_mask.shape[:2]:
            gt_mask = cv2.resize(
                gt_mask.astype("uint8"),
                (enhanced_mask.shape[1], enhanced_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        axes[row_index, 0].imshow(gt_mask, cmap="gray")
        axes[row_index, 0].set_title(f"Ground Truth\n{sample.image_id}")
        axes[row_index, 1].imshow(enhanced_mask, cmap="gray")
        axes[row_index, 1].set_title("Predicted")
        axes[row_index, 0].axis("off")
        axes[row_index, 1].axis("off")

    fig.tight_layout()
    fig.savefig(output_dir / "comparison_after_enhancement.png", bbox_inches="tight")
    plt.close(fig)


def evaluate_split(
    split_name: str,
    samples: list[Sample],
    model: nn.Module,
    loss_fn: nn.Module,
    image_size: int,
    batch_size: int,
    num_workers: int,
    threshold: float,
    device: torch.device,
) -> tuple[list[dict[str, float | int | str]], list[dict[str, float | str]]]:
    dataset = LesionSegmentationDataset(samples, build_transform(image_size, train=False))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    raw_meter = BinaryMaskMeter()
    enhanced_meter = BinaryMaskMeter()
    loss_total = 0.0
    sample_total = 0
    sample_rows: list[dict[str, float | str]] = []
    offset = 0

    model.eval()
    with torch.no_grad():
        for images, masks in tqdm(loader, desc=f"eval {split_name}", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(images)
            loss = loss_fn(logits, masks)

            probabilities = torch.sigmoid(logits).detach().cpu().numpy()[:, 0]
            targets = masks.detach().cpu().numpy()[:, 0] > 0.5
            raw_predictions = probabilities >= threshold
            enhanced_predictions = np.stack([enhance_binary_mask(mask) for mask in raw_predictions], axis=0)

            raw_meter.update(raw_predictions, targets)
            enhanced_meter.update(enhanced_predictions, targets)

            batch_size_actual = images.size(0)
            loss_total += loss.item() * batch_size_actual
            sample_total += batch_size_actual

            batch_samples = samples[offset : offset + batch_size_actual]
            for local_index, sample in enumerate(batch_samples):
                raw_metrics = metrics_from_masks(targets[local_index], raw_predictions[local_index])
                enhanced_metrics = metrics_from_masks(targets[local_index], enhanced_predictions[local_index])
                sample_rows.append(
                    {
                        "split": split_name,
                        "image_id": sample.image_id,
                        "diagnosis": sample.diagnosis,
                        "raw_lesion_iou": raw_metrics["lesion_iou"],
                        "enhanced_lesion_iou": enhanced_metrics["lesion_iou"],
                        "raw_dice": raw_metrics["dice"],
                        "enhanced_dice": enhanced_metrics["dice"],
                        "raw_precision": raw_metrics["precision"],
                        "enhanced_precision": enhanced_metrics["precision"],
                        "raw_recall": raw_metrics["recall"],
                        "enhanced_recall": enhanced_metrics["recall"],
                    }
                )
            offset += batch_size_actual

    mean_loss = loss_total / max(sample_total, 1)
    rows: list[dict[str, float | int | str]] = []
    for variant, meter in [("raw", raw_meter), ("enhanced", enhanced_meter)]:
        metrics = meter.compute()
        rows.append(
            {
                "split": split_name,
                "variant": variant,
                "samples": len(samples),
                "loss": mean_loss,
                **metrics,
            }
        )
    return rows, sample_rows


def plot_history(history_path: Path, output_dir: Path) -> None:
    if not history_path.exists():
        return

    import matplotlib.pyplot as plt
    import pandas as pd

    history = pd.read_csv(history_path)
    if history.empty:
        return

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_miou"], label="train mIoU")
    plt.plot(history["epoch"], history["val_miou"], label="val mIoU")
    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "miou_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_loss"], label="train loss")
    plt.plot(history["epoch"], history["val_loss"], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=150)
    plt.close()


def write_metrics_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(
    path: Path,
    rows: list[dict[str, float | int | str]],
    checkpoint: Path,
    config: dict,
    device: torch.device,
    threshold: float,
    threshold_note: str,
) -> None:
    lines = [
        "# Evaluation Report",
        "",
        f"- Checkpoint: `{checkpoint}`",
        f"- Device: `{device}`",
        f"- Encoder: `{config.get('encoder', 'resnet50')}`",
        f"- Image size: `{config.get('image_size', 384)}`",
        f"- Best epoch: `{config.get('epoch', 'n/a')}`",
        f"- Threshold: `{threshold:.2f}`",
        f"- Threshold selection: {threshold_note}",
        "- Enhanced variant uses thresholding, morphology cleanup, hole filling, and largest connected component.",
        "- Loss is the raw model loss before post-processing and is repeated for the enhanced row for reference.",
        "",
        "| Split | Variant | Samples | Loss | mIoU | Lesion IoU | Dice | Pixel Accuracy | Precision | Recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        loss_value = row["loss"]
        loss_text = f"{float(loss_value):.4f}" if isinstance(loss_value, (float, int)) and not math.isnan(float(loss_value)) else "nan"
        lines.append(
            "| {split} | {variant} | {samples} | {loss} | {miou:.4f} | {lesion_iou:.4f} | {dice:.4f} | "
            "{pixel_accuracy:.4f} | {precision:.4f} | {recall:.4f} |".format(
                split=row["split"],
                variant=row["variant"],
                samples=row["samples"],
                loss=loss_text,
                miou=float(row["miou"]),
                lesion_iou=float(row["lesion_iou"]),
                dice=float(row["dice"]),
                pixel_accuracy=float(row["pixel_accuracy"]),
                precision=float(row["precision"]),
                recall=float(row["recall"]),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained segmentation checkpoint like the thesis report.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True, help="Folder containing train_split.csv/val_split.csv/test_split.csv.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--auto-threshold-split",
        choices=["train", "val", "test"],
        default=None,
        help="Select the best raw threshold on a split before evaluating all requested splits.",
    )
    parser.add_argument(
        "--threshold-metric",
        choices=["miou", "lesion_iou", "dice"],
        default="lesion_iou",
        help="Metric used to choose the best threshold when --auto-threshold-split is enabled.",
    )
    parser.add_argument(
        "--threshold-candidates",
        nargs="+",
        type=float,
        default=None,
        help="Candidate thresholds such as 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7.",
    )
    parser.add_argument("--device", default="cuda", help="Use cuda, cuda:0, cpu, or auto.")
    parser.add_argument("--visualize-samples", type=int, default=6)
    parser.add_argument("--grid-samples", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint.get("config", {})
    encoder = config.get("encoder", "resnet50")
    image_size = int(config.get("image_size", 384))
    output_dir = args.output_dir or (args.split_dir / "evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    model = build_model(encoder, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    loss_fn = build_loss(
        loss_name=str(config.get("loss_name", "bce")),
        bce_weight=float(config.get("bce_weight", 0.5)),
        dice_weight=float(config.get("dice_weight", 0.5)),
    )

    selected_threshold = args.threshold
    threshold_note = "fixed threshold from CLI"
    threshold_rows: list[dict[str, float | str]] = []
    if args.auto_threshold_split is not None:
        search_split_path = args.split_dir / f"{args.auto_threshold_split}_split.csv"
        if not search_split_path.exists():
            raise FileNotFoundError(f"Missing split for threshold search: {search_split_path}")
        search_samples = read_split_csv(search_split_path)
        candidates = args.threshold_candidates or [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
        selected_threshold, threshold_rows = search_best_threshold(
            samples=search_samples,
            model=model,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            thresholds=candidates,
            metric_name=args.threshold_metric,
            device=device,
        )
        threshold_note = (
            f"best threshold from {args.auto_threshold_split} split using {args.threshold_metric}"
        )
        write_metrics_csv(output_dir / "threshold_search.csv", threshold_rows)
        print(f"Selected threshold={selected_threshold:.2f} from {args.auto_threshold_split} split.")

    summary_rows: list[dict[str, float | int | str]] = []
    sample_rows: list[dict[str, float | str]] = []

    for split_name in args.splits:
        split_path = args.split_dir / f"{split_name}_split.csv"
        if not split_path.exists():
            print(f"Skipping {split_name}; missing {split_path}")
            continue

        samples = read_split_csv(split_path)
        split_rows, split_sample_rows = evaluate_split(
            split_name=split_name,
            samples=samples,
            model=model,
            loss_fn=loss_fn,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            threshold=selected_threshold,
            device=device,
        )
        summary_rows.extend(split_rows)
        sample_rows.extend(split_sample_rows)

        vis_dir = output_dir / "visualizations" / split_name
        vis_dir.mkdir(parents=True, exist_ok=True)
        representative_samples = choose_representative_samples(samples, split_sample_rows, args.visualize_samples)
        for sample in representative_samples:
            save_sample_panel(
                sample=sample,
                model=model,
                image_size=image_size,
                threshold=selected_threshold,
                output_dir=vis_dir,
                device=device,
            )
        grid_samples = representative_samples[: args.grid_samples]
        save_enhancement_grid(
            samples=grid_samples,
            model=model,
            image_size=image_size,
            threshold=selected_threshold,
            output_dir=vis_dir,
            device=device,
        )

    write_metrics_csv(output_dir / "evaluation_metrics.csv", summary_rows)
    (output_dir / "evaluation_metrics.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    write_metrics_csv(output_dir / "sample_metrics.csv", sample_rows)
    report_config = dict(config)
    report_config["epoch"] = checkpoint.get("epoch", "n/a")
    write_markdown_report(
        output_dir / "evaluation_report.md",
        summary_rows,
        args.checkpoint,
        report_config,
        device,
        selected_threshold,
        threshold_note,
    )
    plot_history(args.split_dir / "history.csv", output_dir)
    print(output_dir / "evaluation_report.md")


if __name__ == "__main__":
    main()
