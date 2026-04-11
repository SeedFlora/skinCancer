# skinCancer

End-to-end skin lesion segmentation project built on HAM10000 lesion masks, with training, evaluation, reproducible fine-tuning, and Gradio deployment for Hugging Face Spaces.

## What is in this repo

- Binary lesion segmentation with `UNet++` and `ResNet50`
- Group-safe train or val or test split using `lesion_id`
- Diagnosis balancing with `WeightedRandomSampler`
- Paper-oriented fine-tuning recipe using `BCE + Dice`
- 5-method loss benchmark using `BCE`, `Dice`, `Jaccard`, `Focal`, and `BCE + Dice`
- Evaluation with `mIoU`, lesion IoU, Dice, precision, recall, pixel accuracy
- Gradio app with benchmark gallery before release

## Current best result

5-method benchmark winner:

- Method: `Jaccard`
- Validation raw lesion IoU: `0.8943`
- Test raw lesion IoU: `0.9050`
- Test raw Dice: `0.9502`
- Report: `outputs/method_benchmark_30ep/jaccard/evaluation/evaluation_report.md`

## Training configuration explained

This is the exact training stack used in the project, with the role of each component:

| Component | Choice | Why it is used |
|---|---|---|
| Segmentation network | `UNet++` | Better skip-path refinement than plain U-Net, useful for lesion boundary recovery. |
| Encoder backbone | `ResNet50` | Strong ImageNet-pretrained visual features without being too heavy for an 8 GB laptop GPU. |
| Task setup | Binary segmentation | Lesion versus background only, matching the available mask annotation format. |
| Input resolution | `384 x 384` | Keeps more lesion shape detail than very small inputs while still fitting GPU memory. |
| Encoder initialization | ImageNet pretrained | Speeds up convergence and improves generalization on dermoscopy images. |
| Optimizer | `AdamW` | Stable training with decoupled weight decay. |
| Baseline loss | `SoftBCEWithLogitsLoss` | Strong binary baseline for segmentation logits. |
| Improved loss | `0.4 BCE + 0.6 Dice` | Better overlap optimization for lesion masks and class imbalance at the pixel level. |
| Scheduler | `ReduceLROnPlateau` on validation mIoU | Reduces learning rate when validation quality stalls. |
| Early stopping | patience-based | Prevents wasting epochs once validation stops improving. |
| Split strategy | `GroupShuffleSplit` by `lesion_id` | Prevents leakage between train and validation or test images from the same lesion. |
| Class balancing | `WeightedRandomSampler` by diagnosis `dx` | Prevents the dominant `nv` class from overwhelming rarer lesion categories. |
| Augmentation | rotate, flip, brightness or contrast, HSV | Improves robustness to pose, illumination, and color variation. |
| Inference threshold | validation-searched, best remained `0.50` | Keeps inference rule explicit and reproducible. |

### Baseline vs paper run

- Baseline run: `UNet++ + ResNet50 + BCE`
- Paper-ready run: `UNet++ + ResNet50 + BCE + Dice`, fine-tuned from the earlier best checkpoint

### Why only 6 epochs in the paper-ready run

The improved run was not trained from random initialization. It started from the earlier best checkpoint and only fine-tuned the model with a lower learning rate and a stronger segmentation loss. In that setting, a short run is enough to test whether the new recipe gives a measurable gain without spending another full-day training cycle. The gain was real:

- Test lesion IoU: `0.8815 -> 0.9021`
- Test Dice: `0.9370 -> 0.9485`
- Test mIoU: `0.9192 -> 0.9332`

## Repository layout

```text
src/
  train_segmentation.py
  evaluate.py
  predict.py
  export_inference_checkpoint.py
scripts/
  train_and_evaluate.ps1
deploy/
  huggingface-space/
docs/
  kaggle_notebook_comparison.md
  method_benchmark_30ep/
notebooks/
  ham10000_end_to_end_train_eval_gradio.ipynb
requirements.txt
Dockerfile
README.md
```

## Colab notebook

For a single Google Colab notebook that covers setup, Kaggle download, data preview, training, evaluation, export, and Gradio launch with GPU, use:

- `notebooks/ham10000_end_to_end_train_eval_gradio.ipynb`

What it does:

- mounts Google Drive so checkpoints and outputs persist
- clones or pulls this GitHub repo into Drive
- installs pinned Colab-safe dependencies without replacing the Colab GPU PyTorch build
- downloads HAM10000 and the lesion mask dataset from Kaggle
- trains either `from_scratch` or `paper_finetune`
- evaluates with validation threshold search
- exports a slim checkpoint for Gradio
- launches the Gradio app so inference also runs on GPU when CUDA is available

## 5-method benchmark

A 30-epoch maximum benchmark with early stopping is documented in:

- `docs/method_benchmark_30ep/README.md`

Compared methods:

- `BCE`
- `Dice`
- `Jaccard`
- `Focal`
- `BCE + Dice`

Best test result from this benchmark:

- method: `Jaccard`
- test lesion IoU: `0.9050`
- test Dice: `0.9502`
- training time: `224.6 minutes`

## 1. Dataset

This repository expects:

1. HAM10000 images and metadata
2. lesion masks for segmentation

Download commands:

```powershell
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p data\raw\ham10000 --unzip
kaggle datasets download -d tschandl/ham10000-lesion-segmentations -p data\raw\ham10000_masks --unzip
```

Expected structure:

```text
data/
  raw/
    ham10000/
      HAM10000_metadata.csv
      HAM10000_images_part_1/
      HAM10000_images_part_2/
    ham10000_masks/
      HAM10000_segmentations_lesion_tschandl/
```

## 2. Local install

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Notes:

- `requirements.txt` is pinned for reproducibility.
- It uses the CUDA 12.8 PyTorch wheel index.
- If you want CPU-only install, remove the first line in `requirements.txt` and install CPU wheels instead.

## 3. Docker install

Build training container:

```powershell
docker build -t skin-cancer-train .
```

Run with GPU:

```powershell
docker run --gpus all --rm -it `
  -v ${PWD}:/workspace `
  skin-cancer-train
```

Run training inside container:

```powershell
docker run --gpus all --rm -it `
  -v ${PWD}:/workspace `
  skin-cancer-train `
  python src/train_segmentation.py `
    --images data/raw/ham10000 `
    --masks data/raw/ham10000_masks/HAM10000_segmentations_lesion_tschandl `
    --metadata-csv data/raw/ham10000/HAM10000_metadata.csv `
    --output-dir outputs/unetpp_ham10000 `
    --epochs 50 `
    --batch-size 4 `
    --device cuda `
    --amp
```

## 4. Train from scratch

Baseline training:

```powershell
python src\train_segmentation.py `
  --images data\raw\ham10000 `
  --masks data\raw\ham10000_masks\HAM10000_segmentations_lesion_tschandl `
  --metadata-csv data\raw\ham10000\HAM10000_metadata.csv `
  --output-dir outputs\unetpp_ham10000 `
  --epochs 50 `
  --batch-size 4 `
  --num-workers 2 `
  --device cuda `
  --amp
```

Important defaults:

- encoder: `resnet50`
- image size: `384`
- balancing: enabled
- split: lesion-group split
- optimizer: `AdamW`

## 5. Paper-oriented fine-tune

This is the recipe used for the improved run:

```powershell
python src\train_segmentation.py `
  --images data\raw\ham10000 `
  --masks data\raw\ham10000_masks\HAM10000_segmentations_lesion_tschandl `
  --metadata-csv data\raw\ham10000\HAM10000_metadata.csv `
  --output-dir outputs\unetpp_ham10000_paper_v2 `
  --epochs 6 `
  --batch-size 4 `
  --num-workers 2 `
  --device cuda `
  --amp `
  --init-checkpoint outputs\unetpp_ham10000_gpu_full\best.pt `
  --loss-name bce_dice `
  --bce-weight 0.4 `
  --dice-weight 0.6 `
  --learning-rate 5e-5 `
  --scheduler-patience 2 `
  --early-stop-patience 4
```

Why this run matters:

- it starts from the earlier best checkpoint
- it resets optimizer and scheduler
- it uses a more segmentation-friendly loss
- it improves test lesion IoU from `0.8815` to `0.9021`

## 6. Training shortcut

PowerShell shortcut for train plus evaluate plus deploy export:

```powershell
.\scripts\train_and_evaluate.ps1 `
  -BatchSize 4 `
  -Epochs 50 `
  -NumWorkers 2 `
  -OutputDir outputs\unetpp_ham10000_gpu_full
```

Fine-tune with custom loss:

```powershell
.\scripts\train_and_evaluate.ps1 `
  -BatchSize 4 `
  -Epochs 6 `
  -NumWorkers 2 `
  -OutputDir outputs\unetpp_ham10000_paper_v2 `
  -InitCheckpoint outputs\unetpp_ham10000_gpu_full\best.pt `
  -LossName bce_dice `
  -BceWeight 0.4 `
  -DiceWeight 0.6
```

## 7. Evaluation

Evaluate with automatic threshold search on validation:

```powershell
python src\evaluate.py `
  --checkpoint outputs\unetpp_ham10000_paper_v2\best.pt `
  --split-dir outputs\unetpp_ham10000_paper_v2 `
  --output-dir outputs\unetpp_ham10000_paper_v2\evaluation `
  --splits val test `
  --batch-size 4 `
  --num-workers 2 `
  --auto-threshold-split val `
  --threshold-metric lesion_iou `
  --device cuda
```

Key outputs:

```text
evaluation_report.md
evaluation_metrics.csv
evaluation_metrics.json
sample_metrics.csv
threshold_search.csv
loss_curve.png
miou_curve.png
visualizations/
```

## 8. Inference

Single image:

```powershell
python src\predict.py `
  --checkpoint outputs\unetpp_ham10000_paper_v2\best.pt `
  --input data\raw\ham10000\HAM10000_images_part_1\ISIC_0024306.jpg `
  --output-dir outputs\predictions
```

## 9. Gradio and Hugging Face Space

The Gradio Space lives in:

```text
deploy/huggingface-space/
```

Export slim checkpoint:

```powershell
python src\export_inference_checkpoint.py `
  --input outputs\unetpp_ham10000_paper_v2\best.pt `
  --output deploy\huggingface-space\model\best.pt
```

Local run:

```powershell
python deploy\huggingface-space\app.py
```

Or Docker:

```powershell
cd deploy\huggingface-space
docker build -t skin-lesion-segmentation .
docker run --gpus all -p 7860:7860 skin-lesion-segmentation
```

## 10. Reproducibility notes

- `requirements.txt` is pinned
- group split uses `seed=42`
- balancing is on by default
- training logs are written to `history.csv`
- threshold search results are written to `threshold_search.csv`

## 11. What is intentionally not committed

To keep GitHub source control clean:

- raw datasets
- training outputs
- checkpoints
- Hugging Face deploy weights

Generate those locally after cloning the repo.

## 12. Reference docs

- Notebook comparison: `docs/kaggle_notebook_comparison.md`
- Hugging Face Space source: `deploy/huggingface-space`
