# Evaluation Report

- Checkpoint: `outputs\unetpp_ham10000_paper_v2\best.pt`
- Device: `cuda`
- Encoder: `resnet50`
- Image size: `384`
- Best epoch: `6`
- Threshold: `0.50`
- Threshold selection: best threshold from val split using lesion_iou
- Enhanced variant uses thresholding, morphology cleanup, hole filling, and largest connected component.
- Loss is the raw model loss before post-processing and is repeated for the enhanced row for reference.

| Split | Variant | Samples | Loss | mIoU | Lesion IoU | Dice | Pixel Accuracy | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | raw | 1025 | 0.0778 | 0.9246 | 0.8907 | 0.9422 | 0.9690 | 0.9455 | 0.9390 |
| val | enhanced | 1025 | 0.0778 | 0.9008 | 0.8580 | 0.9236 | 0.9580 | 0.9039 | 0.9441 |
| test | raw | 999 | 0.0681 | 0.9332 | 0.9021 | 0.9485 | 0.9731 | 0.9521 | 0.9450 |
| test | enhanced | 999 | 0.0681 | 0.9065 | 0.8649 | 0.9276 | 0.9610 | 0.9046 | 0.9518 |
