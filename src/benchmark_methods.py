from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_METHODS = [
    {
        "id": "bce",
        "label": "BCE",
        "loss_name": "bce",
    },
    {
        "id": "dice",
        "label": "Dice",
        "loss_name": "dice",
    },
    {
        "id": "jaccard",
        "label": "Jaccard",
        "loss_name": "jaccard",
    },
    {
        "id": "focal",
        "label": "Focal",
        "loss_name": "focal",
    },
    {
        "id": "bce_dice",
        "label": "BCE+Dice",
        "loss_name": "bce_dice",
        "bce_weight": 0.4,
        "dice_weight": 0.6,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark multiple skin lesion segmentation training methods.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/method_benchmark_30ep"))
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--scheduler-patience", type=int, default=3)
    parser.add_argument("--early-stop-patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--methods", nargs="+", default=[method["id"] for method in DEFAULT_METHODS])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no-balanced-sampler", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def method_lookup() -> dict[str, dict[str, str | float]]:
    return {method["id"]: method for method in DEFAULT_METHODS}


def run_command(command: list[str], cwd: Path) -> float:
    printable = " ".join(subprocess.list2cmdline([part]) for part in command)
    print(printable)
    start = time.perf_counter()
    subprocess.run(command, cwd=str(cwd), check=True)
    return time.perf_counter() - start


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_metrics(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def get_metric(rows: list[dict[str, str]], split: str, variant: str, key: str) -> float | None:
    for row in rows:
        if row.get("split") == split and row.get("variant") == variant:
            value = row.get(key)
            return None if value is None or value == "" else float(value)
    return None


def read_threshold(path: Path) -> float | None:
    rows = read_metrics(path)
    if not rows:
        return None
    best_row = max(rows, key=lambda row: float(row["selection_value"]))
    return float(best_row["threshold"])


def collect_method_result(method: dict[str, str | float], method_dir: Path, train_time_sec: float, eval_time_sec: float) -> dict[str, str | float]:
    evaluation_dir = method_dir / "evaluation"
    metrics_rows = read_metrics(evaluation_dir / "evaluation_metrics.csv")
    history = pd.read_csv(method_dir / "history.csv")
    training_summary = read_json(method_dir / "training_summary.json")
    return {
        "method_id": method["id"],
        "method_label": method["label"],
        "loss_name": method["loss_name"],
        "completed_epochs": int(training_summary["completed_epochs"]),
        "stopped_early": bool(training_summary["stopped_early"]),
        "train_time_sec": float(training_summary["total_train_time_sec"]),
        "train_time_wall_sec": train_time_sec,
        "eval_time_sec": eval_time_sec,
        "avg_epoch_time_sec": float(training_summary["average_epoch_time_sec"]),
        "best_val_miou": float(training_summary["best_val_miou"]),
        "final_train_loss": float(history["train_loss"].iloc[-1]),
        "final_val_loss": float(history["val_loss"].iloc[-1]),
        "val_raw_miou": get_metric(metrics_rows, "val", "raw", "miou"),
        "val_raw_lesion_iou": get_metric(metrics_rows, "val", "raw", "lesion_iou"),
        "val_raw_dice": get_metric(metrics_rows, "val", "raw", "dice"),
        "test_raw_miou": get_metric(metrics_rows, "test", "raw", "miou"),
        "test_raw_lesion_iou": get_metric(metrics_rows, "test", "raw", "lesion_iou"),
        "test_raw_dice": get_metric(metrics_rows, "test", "raw", "dice"),
        "selected_threshold": read_threshold(evaluation_dir / "threshold_search.csv"),
        "status": "ok",
    }


def has_completed_outputs(method_dir: Path) -> bool:
    return (
        (method_dir / "training_summary.json").exists()
        and (method_dir / "history.csv").exists()
        and (method_dir / "evaluation" / "evaluation_metrics.csv").exists()
        and (method_dir / "evaluation" / "threshold_search.csv").exists()
    )


def plot_training_curves(output_root: Path, results: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()
    chart_specs = [
        ("train_loss", "Training Loss"),
        ("val_loss", "Validation Loss"),
        ("val_lesion_iou", "Validation Lesion IoU"),
        ("val_dice", "Validation Dice"),
    ]

    for _, row in results.iterrows():
        history_path = output_root / str(row["method_id"]) / "history.csv"
        history = pd.read_csv(history_path)
        for axis, (column, title) in zip(axes, chart_specs, strict=True):
            if column in history.columns:
                axis.plot(history["epoch"], history[column], marker="o", linewidth=1.6, label=row["method_label"])
                axis.set_title(title)
                axis.set_xlabel("Epoch")
                axis.grid(alpha=0.25)

    for axis in axes:
        axis.legend()

    figure.tight_layout()
    figure.savefig(output_root / "comparison_curves.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_summary_bars(output_root: Path, results: pd.DataFrame) -> None:
    ranked = results.sort_values("test_raw_lesion_iou", ascending=False).reset_index(drop=True)
    labels = ranked["method_label"].tolist()

    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    bar_color = "#0f766e"

    axes[0, 0].bar(labels, ranked["test_raw_lesion_iou"], color=bar_color)
    axes[0, 0].set_title("Test Lesion IoU")
    axes[0, 0].set_ylim(0.0, 1.0)

    axes[0, 1].bar(labels, ranked["test_raw_dice"], color=bar_color)
    axes[0, 1].set_title("Test Dice")
    axes[0, 1].set_ylim(0.0, 1.0)

    axes[1, 0].bar(labels, ranked["train_time_sec"] / 60.0, color=bar_color)
    axes[1, 0].set_title("Training Time (minutes)")

    axes[1, 1].bar(labels, ranked["completed_epochs"], color=bar_color)
    axes[1, 1].set_title("Completed Epochs")

    for axis in axes.ravel():
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=20)

    figure.tight_layout()
    figure.savefig(output_root / "comparison_summary.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_markdown_report(
    output_root: Path,
    results: pd.DataFrame,
    failures: list[dict[str, str]],
    init_checkpoint: Path | None,
    max_epochs: int,
) -> None:
    ranked = results.sort_values("test_raw_lesion_iou", ascending=False).reset_index(drop=True)
    lines = [
        "# 5-Method Benchmark",
        "",
        "Configuration:",
        "",
        f"- max epochs: `{max_epochs}`",
        f"- early stopping: enabled",
        f"- training initialized from checkpoint: `{init_checkpoint}`" if init_checkpoint else "- training initialized from checkpoint: `none`",
    ]
    lines = [line for line in lines if line != ""]
    lines.extend(
        [
            "",
            "| Rank | Method | Test Lesion IoU | Test Dice | Test mIoU | Val Lesion IoU | Epochs | Train Time (min) | Threshold |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, row in ranked.iterrows():
        lines.append(
            "| {rank} | {label} | {test_iou:.4f} | {test_dice:.4f} | {test_miou:.4f} | {val_iou:.4f} | {epochs} | {minutes:.1f} | {threshold:.2f} |".format(
                rank=index + 1,
                label=row["method_label"],
                test_iou=row["test_raw_lesion_iou"],
                test_dice=row["test_raw_dice"],
                test_miou=row["test_raw_miou"],
                val_iou=row["val_raw_lesion_iou"],
                epochs=int(row["completed_epochs"]),
                minutes=float(row["train_time_sec"]) / 60.0,
                threshold=float(row["selected_threshold"]),
            )
        )

    if failures:
        lines.extend(["", "## Failed methods", ""])
        for failure in failures:
            lines.append(f"- `{failure['method_id']}`: {failure['error']}")

    (output_root / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    repo = repo_root()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    selected_methods = []
    lookup = method_lookup()
    for method_id in args.methods:
        if method_id not in lookup:
            raise ValueError(f"Unsupported method: {method_id}")
        selected_methods.append(lookup[method_id])

    if args.dry_run:
        print("Selected methods:")
        for method in selected_methods:
            print(f"- {method['id']}: {method['label']}")
        return

    failures: list[dict[str, str]] = []
    rows: list[dict[str, str | float]] = []

    for method in selected_methods:
        method_dir = output_root / str(method["id"])
        method_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Running {method['label']} ===")

        if args.reuse_existing and has_completed_outputs(method_dir):
            print(f"Reusing existing outputs for {method['label']} from {method_dir}")
            result = collect_method_result(method, method_dir, train_time_sec=0.0, eval_time_sec=0.0)
            result["max_epochs"] = args.epochs
            rows.append(result)
            continue

        train_command = [
            sys.executable,
            str(repo / "src" / "train_segmentation.py"),
            "--images",
            str(args.images),
            "--masks",
            str(args.masks),
            "--metadata-csv",
            str(args.metadata_csv),
            "--output-dir",
            str(method_dir),
            "--image-size",
            str(args.image_size),
            "--batch-size",
            str(args.batch_size),
            "--epochs",
            str(args.epochs),
            "--learning-rate",
            str(args.learning_rate),
            "--weight-decay",
            str(args.weight_decay),
            "--num-workers",
            str(args.num_workers),
            "--scheduler-patience",
            str(args.scheduler_patience),
            "--early-stop-patience",
            str(args.early_stop_patience),
            "--device",
            str(args.device),
            "--loss-name",
            str(method["loss_name"]),
            "--seed",
            str(args.seed),
        ]

        if args.init_checkpoint:
            train_command.extend(["--init-checkpoint", str(args.init_checkpoint)])
        if args.amp:
            train_command.append("--amp")
        if args.no_balanced_sampler:
            train_command.append("--no-balanced-sampler")
        if "bce_weight" in method:
            train_command.extend(["--bce-weight", str(method["bce_weight"])])
        if "dice_weight" in method:
            train_command.extend(["--dice-weight", str(method["dice_weight"])])

        evaluate_command = [
            sys.executable,
            str(repo / "src" / "evaluate.py"),
            "--checkpoint",
            str(method_dir / "best.pt"),
            "--split-dir",
            str(method_dir),
            "--output-dir",
            str(method_dir / "evaluation"),
            "--splits",
            "val",
            "test",
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--auto-threshold-split",
            "val",
            "--threshold-metric",
            "lesion_iou",
            "--device",
            str(args.device),
        ]

        try:
            train_time_sec = run_command(train_command, repo)
            eval_time_sec = run_command(evaluate_command, repo)
            result = collect_method_result(method, method_dir, train_time_sec, eval_time_sec)
            result["max_epochs"] = args.epochs
            rows.append(result)
        except subprocess.CalledProcessError as error:
            failures.append({"method_id": str(method["id"]), "error": str(error)})
            print(f"Method {method['id']} failed: {error}")

    if not rows:
        raise RuntimeError("No benchmark runs completed successfully.")

    results = pd.DataFrame(rows)
    results = results.sort_values("test_raw_lesion_iou", ascending=False).reset_index(drop=True)
    results.to_csv(output_root / "benchmark_summary.csv", index=False)
    benchmark_config = {
        "images": str(args.images),
        "masks": str(args.masks),
        "metadata_csv": str(args.metadata_csv),
        "output_root": str(output_root),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "device": args.device,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "scheduler_patience": args.scheduler_patience,
        "early_stop_patience": args.early_stop_patience,
        "seed": args.seed,
        "image_size": args.image_size,
        "amp": args.amp,
        "methods": [method["id"] for method in selected_methods],
    }
    (output_root / "benchmark_config.json").write_text(json.dumps(benchmark_config, indent=2), encoding="utf-8")
    plot_training_curves(output_root, results)
    plot_summary_bars(output_root, results)
    write_markdown_report(output_root, results, failures, args.init_checkpoint, args.epochs)
    print(f"Saved benchmark outputs to {output_root}")


if __name__ == "__main__":
    main()
