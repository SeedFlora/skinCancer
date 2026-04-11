# Evaluation Report

- Checkpoint: `outputs\method_benchmark_30ep\jaccard\best.pt`
- Device: `cuda`
- Encoder: `resnet50`
- Image size: `384`
- Best epoch: `19`
- Threshold: `0.35`
- Threshold selection: best threshold from val split using lesion_iou
- Enhanced variant uses thresholding, morphology cleanup, hole filling, and largest connected component.
- Loss is the raw model loss before post-processing and is repeated for the enhanced row for reference.

| Split | Variant | Samples | Loss | mIoU | Lesion IoU | Dice | Pixel Accuracy | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | raw | 1025 | 0.1046 | 0.9271 | 0.8943 | 0.9442 | 0.9701 | 0.9475 | 0.9409 |
| val | enhanced | 1025 | 0.1046 | 0.9036 | 0.8619 | 0.9258 | 0.9592 | 0.9069 | 0.9456 |
| test | raw | 999 | 0.0945 | 0.9351 | 0.9050 | 0.9502 | 0.9739 | 0.9518 | 0.9485 |
| test | enhanced | 999 | 0.0945 | 0.9068 | 0.8655 | 0.9279 | 0.9611 | 0.9029 | 0.9543 |
