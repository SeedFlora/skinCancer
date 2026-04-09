from __future__ import annotations

import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(encoder: str, pretrained: bool) -> torch.nn.Module:
    import segmentation_models_pytorch as smp

    return smp.UnetPlusPlus(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
        activation=None,
    )


def iter_input_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(
        path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run binary skin lesion segmentation inference.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions"))
    parser.add_argument("--encoder", default=None, help="Override encoder from checkpoint config.")
    parser.add_argument("--image-size", type=int, default=None, help="Override image size from checkpoint config.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint.get("config", {})
    encoder = args.encoder or config.get("encoder", "resnet50")
    image_size = args.image_size or int(config.get("image_size", 384))
    pretrained = not bool(config.get("no_pretrained", False))

    device = torch.device(args.device)
    model = build_model(encoder, pretrained=pretrained)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    transform = A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    images = iter_input_images(args.input)
    if not images:
        raise RuntimeError(f"No images found in {args.input}")

    for image_path in images:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        original_size = (image_bgr.shape[1], image_bgr.shape[0])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        augmented = transform(image=image_rgb)
        tensor = augmented["image"].astype("float32").transpose(2, 0, 1)
        tensor = torch.from_numpy(tensor)[None, ...].to(device)

        with torch.no_grad():
            probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

        mask = (probability >= args.threshold).astype("uint8") * 255
        mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
        output_path = args.output_dir / f"{image_path.stem}_mask.png"
        cv2.imwrite(str(output_path), mask)
        print(output_path)


if __name__ == "__main__":
    main()
