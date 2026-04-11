from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_SUFFIXES = ("_segmentation", "_mask", "_lesion")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Sample:
    image_id: str
    image_path: Path
    mask_path: Path
    group: str
    diagnosis: str


class LesionSegmentationDataset(Dataset):
    def __init__(self, samples: list[Sample], transform: A.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {sample.image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot read mask: {sample.mask_path}")
        mask = (mask > 0).astype("float32")

        augmented = self.transform(image=image, mask=mask)
        image = augmented["image"].astype("float32").transpose(2, 0, 1)
        mask = augmented["mask"].astype("float32")[None, ...]

        return torch.from_numpy(image), torch.from_numpy(mask)


class MetricMeter:
    def __init__(self) -> None:
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5) -> None:
        predictions = (torch.sigmoid(logits) >= threshold).float()
        targets = masks.float()

        self.tp += (predictions * targets).sum().item()
        self.fp += (predictions * (1.0 - targets)).sum().item()
        self.fn += ((1.0 - predictions) * targets).sum().item()
        self.tn += ((1.0 - predictions) * (1.0 - targets)).sum().item()

    def compute(self) -> dict[str, float]:
        eps = 1e-7
        lesion_iou = self.tp / (self.tp + self.fp + self.fn + eps)
        background_iou = self.tn / (self.tn + self.fp + self.fn + eps)
        return {
            "miou": (lesion_iou + background_iou) / 2.0,
            "lesion_iou": lesion_iou,
            "dice": (2.0 * self.tp) / (2.0 * self.tp + self.fp + self.fn + eps),
            "pixel_accuracy": (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps),
            "precision": self.tp / (self.tp + self.fp + eps),
            "recall": self.tp / (self.tp + self.fn + eps),
        }


def normalize_mask_key(path: Path) -> str:
    stem = path.stem
    for suffix in MASK_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def iter_images(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def collect_samples(images_root: Path, masks_root: Path, metadata_csv: Path | None) -> list[Sample]:
    mask_by_id: dict[str, Path] = {}
    for mask_path in iter_images(masks_root):
        mask_by_id.setdefault(normalize_mask_key(mask_path), mask_path)

    group_by_id: dict[str, str] = {}
    diagnosis_by_id: dict[str, str] = {}
    if metadata_csv and metadata_csv.exists():
        metadata = pd.read_csv(metadata_csv)
        if {"image_id", "lesion_id"}.issubset(metadata.columns):
            group_by_id = dict(zip(metadata["image_id"].astype(str), metadata["lesion_id"].astype(str)))
        if {"image_id", "dx"}.issubset(metadata.columns):
            diagnosis_by_id = dict(zip(metadata["image_id"].astype(str), metadata["dx"].astype(str)))

    samples: list[Sample] = []
    for image_path in iter_images(images_root):
        image_id = image_path.stem
        mask_path = mask_by_id.get(image_id)
        if mask_path is None:
            continue
        samples.append(
            Sample(
                image_id=image_id,
                image_path=image_path,
                mask_path=mask_path,
                group=group_by_id.get(image_id, image_id),
                diagnosis=diagnosis_by_id.get(image_id, "unknown"),
            )
        )

    if not samples:
        raise RuntimeError(
            "No image-mask pairs found. Check --images, --masks, and mask names "
            "such as ISIC_0024306_segmentation.png."
        )

    return sorted(samples, key=lambda item: item.image_id)


def count_diagnoses(samples: list[Sample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.diagnosis] = counts.get(sample.diagnosis, 0) + 1
    return dict(sorted(counts.items()))


def build_balanced_sampler(samples: list[Sample], enabled: bool, seed: int) -> WeightedRandomSampler | None:
    if not enabled:
        return None

    counts = count_diagnoses(samples)
    if len(counts) <= 1:
        return None

    weights = torch.tensor([1.0 / counts[sample.diagnosis] for sample in samples], dtype=torch.double)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(samples),
        replacement=True,
        generator=generator,
    )


def group_split(
    samples: list[Sample],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    if val_fraction <= 0 or val_fraction >= 1:
        raise ValueError("--val-fraction must be between 0 and 1.")
    if test_fraction < 0 or test_fraction >= 1:
        raise ValueError("--test-fraction must be between 0 and 1.")
    if val_fraction + test_fraction >= 1:
        raise ValueError("--val-fraction + --test-fraction must be less than 1.")

    groups = np.array([sample.group for sample in samples])
    sample_indices = np.arange(len(samples))
    holdout_fraction = val_fraction + test_fraction

    first_split = GroupShuffleSplit(n_splits=1, test_size=holdout_fraction, random_state=seed)
    train_idx, holdout_idx = next(first_split.split(sample_indices, groups=groups))
    train = [samples[i] for i in train_idx]
    holdout = [samples[i] for i in holdout_idx]

    if test_fraction == 0:
        return train, holdout, []

    holdout_groups = np.array([sample.group for sample in holdout])
    holdout_indices = np.arange(len(holdout))
    relative_test_fraction = test_fraction / holdout_fraction
    second_split = GroupShuffleSplit(n_splits=1, test_size=relative_test_fraction, random_state=seed)
    val_idx, test_idx = next(second_split.split(holdout_indices, groups=holdout_groups))

    val = [holdout[i] for i in val_idx]
    test = [holdout[i] for i in test_idx]
    return train, val, test


def build_transform(image_size: int, train: bool) -> A.Compose:
    transforms: list[A.BasicTransform] = [A.Resize(image_size, image_size)]
    if train:
        transforms.extend(
            [
                A.Rotate(limit=35, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.35),
                A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=8, p=0.25),
            ]
        )
    transforms.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return A.Compose(transforms)


def build_model(encoder: str, pretrained: bool) -> nn.Module:
    import segmentation_models_pytorch as smp

    return smp.UnetPlusPlus(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
        activation=None,
    )


class WeightedSegmentationLoss(nn.Module):
    def __init__(self, terms: list[tuple[float, nn.Module]]) -> None:
        super().__init__()
        self.terms = nn.ModuleList([module for _, module in terms])
        self.weights = [weight for weight, _ in terms]

    def forward(self, logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        total = logits.new_tensor(0.0)
        for weight, module in zip(self.weights, self.terms, strict=True):
            total = total + weight * module(logits, masks)
        return total


def build_loss(
    loss_name: str = "bce",
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
) -> nn.Module:
    import segmentation_models_pytorch as smp

    bce = smp.losses.SoftBCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
    jaccard = smp.losses.JaccardLoss(mode="binary", from_logits=True)
    focal = smp.losses.FocalLoss(mode="binary")

    if loss_name == "bce":
        return bce
    if loss_name == "dice":
        return dice
    if loss_name == "jaccard":
        return jaccard
    if loss_name == "focal":
        return focal
    if loss_name == "bce_dice":
        return WeightedSegmentationLoss(
            [
                (bce_weight, bce),
                (dice_weight, dice),
            ]
        )
    raise ValueError(f"Unsupported loss_name: {loss_name}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    amp_enabled: bool,
    desc: str,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    meter = MetricMeter()
    loss_total = 0.0
    sample_total = 0

    for images, masks in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(images)
                loss = loss_fn(logits, masks)

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = images.size(0)
        loss_total += loss.item() * batch_size
        sample_total += batch_size
        meter.update(logits.detach(), masks.detach())

    metrics = meter.compute()
    metrics["loss"] = loss_total / max(sample_total, 1)
    return metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    best_miou: float,
    args: argparse.Namespace,
) -> None:
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    torch.save(
        {
            "epoch": epoch,
            "best_miou": best_miou,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "config": config,
        },
        path,
    )


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was requested, but torch.cuda.is_available() is False.")
    device = torch.device(device_name)
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        print(f"Using GPU: cuda:{index} - {torch.cuda.get_device_name(index)}")
    else:
        print("Using CPU. Pass --device cuda to require GPU training.")
    return device


def write_split_csv(output_dir: Path, split_name: str, samples: list[Sample]) -> None:
    with (output_dir / f"{split_name}_split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "group", "diagnosis", "image_path", "mask_path"])
        for sample in samples:
            writer.writerow([sample.image_id, sample.group, sample.diagnosis, sample.image_path, sample.mask_path])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train UNet++ ResNet50 for binary skin lesion segmentation.")
    parser.add_argument("--images", type=Path, required=True, help="Root folder containing HAM10000 images.")
    parser.add_argument("--masks", type=Path, required=True, help="Root folder containing binary segmentation masks.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="Optional HAM10000_metadata.csv for lesion_id group split.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unetpp_ham10000"))
    parser.add_argument("--resume-checkpoint", type=Path, default=None, help="Resume from last.pt or another checkpoint.")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Load model weights from a checkpoint but reset optimizer, scheduler, and history.",
    )
    parser.add_argument("--encoder", default="resnet50")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int, default=30)
    parser.add_argument("--scheduler-patience", type=int, default=10)
    parser.add_argument("--device", default="cuda", help="Use cuda, cuda:0, cpu, or auto.")
    parser.add_argument("--loss-name", choices=["bce", "dice", "jaccard", "focal", "bce_dice"], default="bce")
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument(
        "--no-balanced-sampler",
        action="store_true",
        help="Disable inverse-frequency diagnosis oversampling for training.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume_checkpoint and args.init_checkpoint:
        raise ValueError("Use either --resume-checkpoint or --init-checkpoint, not both.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    samples = collect_samples(args.images, args.masks, args.metadata_csv)
    train_samples, val_samples, test_samples = group_split(
        samples,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    write_split_csv(args.output_dir, "train", train_samples)
    write_split_csv(args.output_dir, "val", val_samples)
    if test_samples:
        write_split_csv(args.output_dir, "test", test_samples)

    distributions = {
        "train": count_diagnoses(train_samples),
        "val": count_diagnoses(val_samples),
        "test": count_diagnoses(test_samples),
    }
    train_sampler = build_balanced_sampler(
        train_samples,
        enabled=not args.no_balanced_sampler,
        seed=args.seed,
    )

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(
        {
            "sample_count": len(samples),
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "test_count": len(test_samples),
            "diagnosis_distribution": distributions,
            "balanced_sampler": train_sampler is not None,
        }
    )
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output_dir / "diagnosis_distribution.json").write_text(
        json.dumps(distributions, indent=2),
        encoding="utf-8",
    )

    if train_sampler is not None:
        target_per_class = len(train_samples) / len(distributions["train"])
        print(
            "Using balanced diagnosis sampler; "
            f"expected per-class samples per epoch ~= {target_per_class:.1f}. "
            "On-the-fly augmentation stays enabled."
        )
    else:
        print("Balanced diagnosis sampler is disabled or unavailable; using shuffled training data.")

    train_dataset = LesionSegmentationDataset(train_samples, build_transform(args.image_size, train=True))
    val_dataset = LesionSegmentationDataset(val_samples, build_transform(args.image_size, train=False))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = resolve_device(args.device)
    model = build_model(args.encoder, pretrained=not args.no_pretrained).to(device)
    loss_fn = build_loss(
        loss_name=args.loss_name,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.1,
        patience=args.scheduler_patience,
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_miou = -1.0
    start_epoch = 1
    if args.init_checkpoint:
        try:
            checkpoint = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        print(f"Initialized model weights from {args.init_checkpoint}; optimizer and scheduler were reset.")

    if args.resume_checkpoint:
        try:
            checkpoint = torch.load(args.resume_checkpoint, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(args.resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        best_miou = float(checkpoint.get("best_miou", -1.0))
        start_epoch = int(checkpoint["epoch"]) + 1
        print(
            f"Resuming from {args.resume_checkpoint} at epoch {start_epoch}; "
            f"best val_miou={best_miou:.4f}."
        )

    epochs_without_improvement = 0
    history_path = args.output_dir / "history.csv"
    fieldnames = [
        "epoch",
        "lr",
        "epoch_time_sec",
        "cumulative_time_sec",
        "train_loss",
        "train_miou",
        "train_lesion_iou",
        "train_dice",
        "train_pixel_accuracy",
        "train_precision",
        "train_recall",
        "val_loss",
        "val_miou",
        "val_lesion_iou",
        "val_dice",
        "val_pixel_accuracy",
        "val_precision",
        "val_recall",
    ]

    append_history = bool(args.resume_checkpoint and history_path.exists() and history_path.stat().st_size > 0)
    cumulative_time_sec = 0.0
    if append_history:
        try:
            history_frame = pd.read_csv(history_path)
            if "cumulative_time_sec" in history_frame.columns and not history_frame.empty:
                cumulative_time_sec = float(history_frame["cumulative_time_sec"].iloc[-1])
        except (pd.errors.EmptyDataError, FileNotFoundError):
            cumulative_time_sec = 0.0

    final_epoch = start_epoch - 1
    stopped_early = False
    with history_path.open("a" if append_history else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not append_history:
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs + 1):
            epoch_start = time.perf_counter()
            train_metrics = run_epoch(
                model,
                train_loader,
                loss_fn,
                device,
                optimizer,
                scaler,
                amp_enabled,
                desc=f"train {epoch}/{args.epochs}",
            )
            val_metrics = run_epoch(
                model,
                val_loader,
                loss_fn,
                device,
                optimizer=None,
                scaler=scaler,
                amp_enabled=False,
                desc=f"val {epoch}/{args.epochs}",
            )
            scheduler.step(val_metrics["miou"])
            epoch_time_sec = time.perf_counter() - epoch_start
            cumulative_time_sec += epoch_time_sec
            final_epoch = epoch

            row = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_time_sec": epoch_time_sec,
                "cumulative_time_sec": cumulative_time_sec,
                "train_loss": train_metrics["loss"],
                "train_miou": train_metrics["miou"],
                "train_lesion_iou": train_metrics["lesion_iou"],
                "train_dice": train_metrics["dice"],
                "train_pixel_accuracy": train_metrics["pixel_accuracy"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
                "val_loss": val_metrics["loss"],
                "val_miou": val_metrics["miou"],
                "val_lesion_iou": val_metrics["lesion_iou"],
                "val_dice": val_metrics["dice"],
                "val_pixel_accuracy": val_metrics["pixel_accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
            }
            writer.writerow(row)
            handle.flush()

            print(
                f"epoch={epoch:03d} "
                f"epoch_time_sec={epoch_time_sec:.2f} "
                f"train_loss={train_metrics['loss']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_miou={val_metrics['miou']:.4f} "
                f"val_lesion_iou={val_metrics['lesion_iou']:.4f} "
                f"val_dice={val_metrics['dice']:.4f}"
            )

            improved = val_metrics["miou"] > best_miou
            if improved:
                best_miou = val_metrics["miou"]
                epochs_without_improvement = 0
                save_checkpoint(args.output_dir / "best.pt", model, optimizer, scheduler, epoch, best_miou, args)
            else:
                epochs_without_improvement += 1

            save_checkpoint(args.output_dir / "last.pt", model, optimizer, scheduler, epoch, best_miou, args)

            if epochs_without_improvement >= args.early_stop_patience:
                print(f"Early stopping at epoch {epoch}; best val_miou={best_miou:.4f}.")
                stopped_early = True
                break

    training_summary = {
        "completed_epochs": final_epoch,
        "max_epochs": args.epochs,
        "best_val_miou": best_miou,
        "total_train_time_sec": cumulative_time_sec,
        "average_epoch_time_sec": cumulative_time_sec / max(final_epoch, 1),
        "stopped_early": stopped_early,
        "loss_name": args.loss_name,
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(training_summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
