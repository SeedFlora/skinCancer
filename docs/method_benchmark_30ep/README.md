# 5-Method 30-Epoch Benchmark

This benchmark compares five loss-based training methods on the same segmentation setup:

- architecture: `UNet++`
- encoder: `ResNet50`
- input size: `384 x 384`
- dataset split: lesion-group split using `lesion_id`
- balancing: diagnosis-balanced sampler using `dx`
- maximum epochs: `30`
- early stopping: enabled with patience `6`
- scheduler: `ReduceLROnPlateau` with patience `3`
- initialization: `outputs/unetpp_ham10000_gpu_full/best.pt`

The comparison is a controlled loss ablation. Architecture, split, sampler, augmentation, optimizer, and checkpoint initialization are kept fixed.

## Result Ranking

| Rank | Method | Test Lesion IoU | Test Dice | Test mIoU | Val Lesion IoU | Epochs | Early Stop | Train Time |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 1 | Jaccard | `0.9050` | `0.9502` | `0.9351` | `0.8943` | `25` | yes | `224.6 min` |
| 2 | Focal | `0.9047` | `0.9500` | `0.9350` | `0.8913` | `21` | yes | `205.5 min` |
| 3 | Dice | `0.9042` | `0.9497` | `0.9346` | `0.8931` | `25` | yes | `246.7 min` |
| 4 | BCE+Dice | `0.9041` | `0.9496` | `0.9344` | `0.8951` | `30` | no | `288.2 min` |
| 5 | BCE | `0.9034` | `0.9493` | `0.9340` | `0.8930` | `18` | yes | `172.7 min` |

Total GPU training time across the five runs was about `18.96 hours`. Evaluation and plotting time are not included in that training-time total.

## Visual Evaluation

Training and validation curves:

![Training and validation curves](comparison_curves.png)

Metric and timing summary:

![Metric and timing summary](comparison_summary.png)

## Interpretation

`Jaccard` produced the best test-set lesion IoU and Dice among the five methods. The differences are small, but consistent enough to use `Jaccard` as the best loss candidate from this benchmark.

`BCE+Dice` reached the best validation lesion IoU, but did not win on the held-out test split and ran through all 30 epochs without early stopping. For a paper, that is useful: it suggests `BCE+Dice` is strong on validation, while `Jaccard` generalizes slightly better on the test split.

Raw numeric results are available in:

- `benchmark_summary.csv`
