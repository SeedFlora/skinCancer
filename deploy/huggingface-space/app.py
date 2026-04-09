from __future__ import annotations

import csv
import inspect
import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
BENCHMARK_DIR = ASSETS_DIR / "benchmark"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(APP_DIR / "model" / "best.pt")))
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODEL: torch.nn.Module | None = None
MODEL_CONFIG: dict = {}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

APP_CSS = """
:root {
  --page-bg: #e9f5f7;
  --card-bg: #ffffff;
  --line: #c9dfe5;
  --ink: #102330;
  --muted: #3f5964;
  --accent: #0f766e;
  --accent-strong: #115e59;
  --banner: #123d46;
}

body, .gradio-container {
  background: var(--page-bg);
  color: var(--ink);
}

.gradio-container {
  max-width: 1180px !important;
}

.hero-banner {
  position: relative;
  overflow: hidden;
  min-height: 188px;
  border: 1px solid rgba(232, 251, 252, 0.22);
  border-radius: 8px;
  background: var(--banner);
  padding: 22px 24px 18px;
  margin-bottom: 12px;
}

.hero-copy {
  position: relative;
  z-index: 2;
  max-width: 690px;
}

.hero-kicker {
  display: inline-block;
  margin-bottom: 8px;
  padding: 4px 10px;
  border-radius: 8px;
  border: 1px solid rgba(232, 251, 252, 0.35);
  color: #e8fbfc;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.02em;
}

.hero-banner h1 {
  margin: 0;
  color: #f8feff;
  font-size: 29px;
  line-height: 1.18;
}

.hero-banner p {
  margin: 10px 0 0;
  color: #d5eef1;
  font-size: 14px;
  line-height: 1.55;
}

.hero-stats {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 16px;
}

.hero-chip {
  border: 1px solid rgba(232, 251, 252, 0.28);
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.06);
  color: #f8feff;
  padding: 8px 12px;
  font-size: 13px;
}

.hero-art {
  position: absolute;
  right: 14px;
  bottom: -8px;
  width: min(38%, 290px);
  opacity: 0.96;
}

.metric-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 6px 0 16px;
}

.metric-card {
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--card-bg);
  padding: 14px 16px;
}

.metric-label {
  color: #436270;
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
}

.metric-value {
  margin-top: 6px;
  color: var(--ink);
  font-size: 28px;
  font-weight: 700;
  line-height: 1;
}

.metric-sub {
  margin-top: 8px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.45;
}

.section-note {
  color: var(--muted);
  font-size: 14px;
  margin: 0 0 10px;
}

#inference-panel,
#benchmark-panel {
  border: 1px solid var(--line);
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.8);
}

.gr-button-primary,
button.primary {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
}

.gr-button-primary:hover,
button.primary:hover {
  background: var(--accent-strong) !important;
  border-color: var(--accent-strong) !important;
}

.gr-tab {
  border-radius: 8px !important;
}

@media (max-width: 900px) {
  .hero-banner {
    min-height: 170px;
    padding-right: 20px;
  }

  .hero-banner h1 {
    font-size: 24px;
  }

  .hero-art {
    width: 160px;
    opacity: 0.38;
  }

  .metric-grid {
    grid-template-columns: 1fr;
  }
}
"""


def read_text_if_exists(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def load_benchmark_rows() -> list[dict[str, str]]:
    path = BENCHMARK_DIR / "evaluation_metrics.csv"
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def get_metric_row(rows: list[dict[str, str]], split: str, variant: str) -> dict[str, str] | None:
    for row in rows:
        if row.get("split") == split and row.get("variant") == variant:
            return row
    return None


def format_metric(value: str | None) -> str:
    if value is None or value == "":
        return "-"
    return f"{float(value):.4f}"


def build_benchmark_metrics_html() -> str:
    rows = load_benchmark_rows()
    cards: list[str] = []
    definitions = [
        ("test", "raw", "Test Raw"),
        ("val", "raw", "Val Raw"),
        ("test", "enhanced", "Test Enhanced"),
    ]
    for split, variant, label in definitions:
        row = get_metric_row(rows, split, variant)
        if row is None:
            continue
        cards.append(
            f"""
            <div class="metric-card">
              <div class="metric-label">{label}</div>
              <div class="metric-value">{format_metric(row.get("lesion_iou"))}</div>
              <div class="metric-sub">
                mIoU {format_metric(row.get("miou"))}<br>
                Dice {format_metric(row.get("dice"))}<br>
                Precision {format_metric(row.get("precision"))} | Recall {format_metric(row.get("recall"))}
              </div>
            </div>
            """
        )
    if not cards:
        return ""
    return f'<div class="metric-grid">{"".join(cards)}</div>'


def build_hero_html() -> str:
    rows = load_benchmark_rows()
    test_raw = get_metric_row(rows, "test", "raw")
    chips = [
        '<div class="hero-chip">UNet++ ResNet50</div>',
        '<div class="hero-chip">HAM10000 lesion segmentation</div>',
        '<div class="hero-chip">GPU-ready for Hugging Face Spaces</div>',
    ]
    if test_raw is not None:
        chips.extend(
            [
                f'<div class="hero-chip">Test lesion IoU {format_metric(test_raw.get("lesion_iou"))}</div>',
                f'<div class="hero-chip">Dice {format_metric(test_raw.get("dice"))}</div>',
            ]
        )
    svg = read_text_if_exists(ASSETS_DIR / "korean-skincare-silhouette.svg")
    return f"""
    <section class="hero-banner">
      <div class="hero-copy">
        <div class="hero-kicker">Skin Health Segmentation</div>
        <h1>Deteksi area lesi kulit dengan tampilan klinis yang ringan dan bersih.</h1>
        <p>
          Upload citra dermoscopy, bandingkan raw mask dan enhanced mask, lalu cek benchmark validasi
          sebelum model dipindahkan ke rilis Gradio final.
        </p>
        <div class="hero-stats">
          {''.join(chips)}
        </div>
      </div>
      <div class="hero-art">{svg}</div>
    </section>
    """


def load_benchmark_gallery() -> list[tuple[Image.Image, str]]:
    items: list[tuple[Image.Image, str]] = []
    comparison_path = BENCHMARK_DIR / "comparison_after_enhancement.png"
    if comparison_path.exists():
        with Image.open(comparison_path) as image:
            items.append((image.copy(), "Ground truth versus predicted setelah enhancement"))

    for panel_path in sorted(BENCHMARK_DIR.glob("*_panel.png")):
        caption = panel_path.stem.replace("_panel", "").replace("_", " ")
        with Image.open(panel_path) as image:
            items.append((image.copy(), caption))
    return items


BENCHMARK_SUMMARY = read_text_if_exists(BENCHMARK_DIR / "benchmark_summary.md")
BENCHMARK_REPORT = read_text_if_exists(BENCHMARK_DIR / "evaluation_report.md")
BENCHMARK_METRICS_HTML = build_benchmark_metrics_html()
BENCHMARK_GALLERY = load_benchmark_gallery()
BLOCKS_SUPPORTS_CSS = "css" in inspect.signature(gr.Blocks).parameters
LAUNCH_SUPPORTS_CSS = "css" in inspect.signature(gr.Blocks.launch).parameters


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_model(encoder: str) -> torch.nn.Module:
    import segmentation_models_pytorch as smp

    return smp.UnetPlusPlus(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )


def get_model() -> torch.nn.Module:
    global MODEL, MODEL_CONFIG
    if MODEL is not None:
        return MODEL

    if not MODEL_PATH.exists():
        raise gr.Error(f"Checkpoint tidak ditemukan: {MODEL_PATH}. Letakkan `best.pt` di folder model/.")

    checkpoint = load_checkpoint(MODEL_PATH)
    MODEL_CONFIG = checkpoint.get("config", {})
    encoder = MODEL_CONFIG.get("encoder", "resnet50")
    model = build_model(encoder)
    model.load_state_dict(checkpoint["model_state"])
    model.to(DEVICE)
    model.eval()
    MODEL = model
    return MODEL


def preprocess(image: Image.Image, image_size: int) -> torch.Tensor:
    resized = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(resized).astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(array.transpose(2, 0, 1))[None, ...]
    return tensor.to(DEVICE)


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


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    image_array = image.astype(np.float32).copy()
    color_array = np.array(color, dtype=np.float32)
    image_array[mask] = image_array[mask] * 0.55 + color_array * 0.45
    return Image.fromarray(image_array.astype(np.uint8))


def probability_to_image(probability: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(probability * 255.0, 0, 255).astype(np.uint8))


def metrics_from_masks(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    target = target.astype(bool)
    prediction = prediction.astype(bool)
    tp = float(np.logical_and(prediction, target).sum())
    fp = float(np.logical_and(prediction, np.logical_not(target)).sum())
    fn = float(np.logical_and(np.logical_not(prediction), target).sum())
    tn = float(np.logical_and(np.logical_not(prediction), np.logical_not(target)).sum())
    eps = 1e-7
    lesion_iou = tp / (tp + fp + fn + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    pixel_accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "lesion_iou": lesion_iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "pixel_accuracy": pixel_accuracy,
    }


def make_comparison_panel(
    image: np.ndarray,
    ground_truth: np.ndarray,
    raw_prediction: np.ndarray,
    enhanced_prediction: np.ndarray,
) -> Image.Image:
    gt_overlay = np.array(overlay_mask(image, ground_truth, (0, 210, 0)))
    raw_overlay = np.array(overlay_mask(image, raw_prediction, (255, 70, 45)))
    enhanced_overlay = np.array(overlay_mask(image, enhanced_prediction, (0, 180, 255)))
    gt_tile = np.repeat((ground_truth.astype(np.uint8) * 255)[:, :, None], 3, axis=2)
    raw_tile = np.repeat((raw_prediction.astype(np.uint8) * 255)[:, :, None], 3, axis=2)
    enhanced_tile = np.repeat((enhanced_prediction.astype(np.uint8) * 255)[:, :, None], 3, axis=2)
    top_row = np.concatenate([image, gt_tile, raw_tile], axis=1)
    bottom_row = np.concatenate([enhanced_tile, raw_overlay, enhanced_overlay], axis=1)
    panel = np.concatenate([top_row, bottom_row], axis=0)
    return Image.fromarray(panel)


def segment(
    image: Image.Image,
    threshold: float,
    ground_truth_mask: Image.Image | None,
) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image, Image.Image, Image.Image | None, str, str]:
    if image is None:
        raise gr.Error("Upload gambar dulu.")

    model = get_model()
    image_size = int(MODEL_CONFIG.get("image_size", 384))
    original_rgb = np.asarray(image.convert("RGB"))
    tensor = preprocess(image, image_size)

    with torch.no_grad():
        probability = torch.sigmoid(model(tensor))[0, 0].detach().cpu().numpy()

    probability = cv2.resize(probability, (original_rgb.shape[1], original_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    raw_mask = probability >= threshold
    enhanced_mask = enhance_binary_mask(raw_mask)

    raw_mask_image = Image.fromarray(raw_mask.astype(np.uint8) * 255)
    enhanced_mask_image = Image.fromarray(enhanced_mask.astype(np.uint8) * 255)
    probability_image = probability_to_image(probability)
    raw_overlay = overlay_mask(original_rgb, raw_mask, (255, 70, 45))
    enhanced_overlay = overlay_mask(original_rgb, enhanced_mask, (0, 180, 255))

    comparison_panel: Image.Image | None = None
    metrics_md = "Ground truth mask belum diisi."
    if ground_truth_mask is not None:
        gt = np.asarray(ground_truth_mask.convert("L").resize(image.size, Image.Resampling.NEAREST)) > 0
        raw_metrics = metrics_from_masks(gt, raw_mask)
        enhanced_metrics = metrics_from_masks(gt, enhanced_mask)
        comparison_panel = make_comparison_panel(original_rgb, gt, raw_mask, enhanced_mask)
        metrics_md = "\n".join(
            [
                "### Metrics",
                "",
                "| Variant | Lesion IoU | Dice | Precision | Recall | Pixel Accuracy |",
                "|---|---:|---:|---:|---:|---:|",
                "| Raw | {lesion_iou:.4f} | {dice:.4f} | {precision:.4f} | {recall:.4f} | {pixel_accuracy:.4f} |".format(**raw_metrics),
                "| Enhanced | {lesion_iou:.4f} | {dice:.4f} | {precision:.4f} | {recall:.4f} | {pixel_accuracy:.4f} |".format(**enhanced_metrics),
            ]
        )

    status = (
        f"Device: `{DEVICE}`\n\n"
        f"Model: `{MODEL_PATH}`\n\n"
        f"Threshold: `{threshold:.2f}`\n\n"
        f"Output utama: raw probability, raw mask, dan raw overlay. Enhanced mask disediakan sebagai opsi visual."
    )
    return (
        probability_image,
        raw_mask_image,
        enhanced_mask_image,
        raw_overlay,
        enhanced_overlay,
        comparison_panel,
        metrics_md,
        status,
    )


blocks_kwargs = {"title": "Skin Lesion Segmentation"}
if BLOCKS_SUPPORTS_CSS and not LAUNCH_SUPPORTS_CSS:
    blocks_kwargs["css"] = APP_CSS

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(build_hero_html())
    with gr.Tabs():
        with gr.Tab("Analisis Lesi"):
            gr.Markdown(
                '<p class="section-note">Utamakan raw mask untuk prediksi akhir. Enhanced mask tetap tersedia untuk melihat hasil pembersihan boundary.</p>'
            )
            with gr.Column(elem_id="inference-panel"):
                with gr.Row():
                    with gr.Column():
                        input_image = gr.Image(type="pil", label="Citra Dermoscopy")
                        gt_mask_input = gr.Image(type="pil", label="Ground Truth Mask")
                        threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Threshold")
                        button = gr.Button("Segmentasi")
                    with gr.Column():
                        metrics_output = gr.Markdown()
                        status_output = gr.Markdown()
                with gr.Row():
                    probability_output = gr.Image(type="pil", label="Raw Probability")
                    raw_mask_output = gr.Image(type="pil", label="Raw Mask (Recommended)")
                    enhanced_mask_output = gr.Image(type="pil", label="Enhanced Mask")
                with gr.Row():
                    raw_overlay_output = gr.Image(type="pil", label="Raw Overlay (Recommended)")
                    enhanced_overlay_output = gr.Image(type="pil", label="Enhanced Overlay")
                    comparison_output = gr.Image(type="pil", label="Comparison Panel")

        with gr.Tab("Benchmark Validasi"):
            with gr.Column(elem_id="benchmark-panel"):
                if BENCHMARK_METRICS_HTML:
                    gr.HTML(BENCHMARK_METRICS_HTML)
                if BENCHMARK_SUMMARY:
                    gr.Markdown(BENCHMARK_SUMMARY)
                if BENCHMARK_GALLERY:
                    gr.Gallery(
                        value=BENCHMARK_GALLERY,
                        label="Perbandingan Gambar Sebelum Rilis",
                        columns=2,
                        object_fit="contain",
                        height="auto",
                    )
                else:
                    gr.Markdown("Benchmark image belum tersedia.")
                if BENCHMARK_REPORT:
                    with gr.Accordion("Laporan Evaluasi Lengkap", open=False):
                        gr.Markdown(BENCHMARK_REPORT)

    button.click(
        fn=segment,
        inputs=[input_image, threshold, gt_mask_input],
        outputs=[
            probability_output,
            raw_mask_output,
            enhanced_mask_output,
            raw_overlay_output,
            enhanced_overlay_output,
            comparison_output,
            metrics_output,
            status_output,
        ],
    )


if __name__ == "__main__":
    launch_kwargs = {}
    if LAUNCH_SUPPORTS_CSS:
        launch_kwargs["css"] = APP_CSS
    demo.launch(**launch_kwargs)
