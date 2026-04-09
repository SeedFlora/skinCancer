from __future__ import annotations

import argparse
from pathlib import Path

import torch


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a slim inference checkpoint for Gradio or Hugging Face Spaces.")
    parser.add_argument("--input", type=Path, required=True, help="Training checkpoint such as best.pt.")
    parser.add_argument("--output", type=Path, required=True, help="Slim output checkpoint for inference.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = load_checkpoint(args.input)
    slim_checkpoint = {
        "epoch": checkpoint.get("epoch"),
        "best_miou": checkpoint.get("best_miou"),
        "model_state": checkpoint["model_state"],
        "config": checkpoint.get("config", {}),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim_checkpoint, args.output)

    input_size_mb = args.input.stat().st_size / (1024 * 1024)
    output_size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved {args.output}")
    print(f"Input size : {input_size_mb:.2f} MB")
    print(f"Output size: {output_size_mb:.2f} MB")


if __name__ == "__main__":
    main()
