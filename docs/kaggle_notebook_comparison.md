# Kaggle Notebook Comparison

## Notebook 1: `cs200-1-skin-lesion-segmentation-classification.ipynb`

- Fokus utamanya klasifikasi 7 kelas HAM10000, bukan benchmark segmentasi yang setara.
- Segmentasi disebut sebagai langkah bantu untuk klasifikasi dan malah menunjuk ke notebook U-Net lain.
- Hasil yang ditonjolkan adalah accuracy klasifikasi `VGG16`, `ResNet50`, dan ensemble, jadi tidak fair dibanding model segmentasi kita.
- Split yang dipakai berbasis gambar biasa, bukan lesion-group split. Ini lebih longgar daripada split kita yang memisahkan `lesion_id`.

## Notebook 2: `skin-cancer-segmentation-using-the-darun-model.ipynb`

- Ini memang notebook segmentasi, tetapi datasetnya bukan HAM10000 full image-plus-mask yang kita pakai.
- Data dibaca dari `trainx/*.bmp` dan `trainy/*.bmp`, dengan ukuran efektif sekitar 200 gambar awal.
- Setelah `train_test_split`, augmentasi dilakukan lalu validation diambil dari data yang sudah diaugmentasi. Itu berisiko membuat train dan validation terlalu mirip.
- Modelnya lebih kuat untuk boundary detail: Dilated Attention ResUNet, input `224 x 224`, optimizer `Adam`, loss Jaccard, lalu thresholding biner saat evaluasi.
- Angka tinggi mereka masuk akal untuk setup yang lebih kecil dan lebih longgar, tetapi tidak apple-to-apple dengan pipeline kita.

## Kenapa hasil mereka bisa tampak lebih tinggi

1. Dataset lebih kecil dan kemungkinan lebih homogen.
2. Validation split lebih permisif, terutama pada notebook DARUN.
3. Metrik akhir dihitung setelah thresholding biner, jadi tampilan mask sudah "dibersihkan".
4. Notebook Alex menonjolkan klasifikasi, bukan segmentasi murni.

## Apa yang beda di pipeline kita

- Dataset: `10015` pasangan image-mask HAM10000.
- Split: lesion-group split via `lesion_id`, jadi tidak ada kebocoran antar foto lesi yang sama.
- Balancing: diagnosis imbalance ditangani dengan `WeightedRandomSampler`.
- Augmentasi: rotation, flip, brightness or contrast, dan hue or saturation or value secara on-the-fly.
- Model: `UNet++` dengan encoder `ResNet50`, input `384 x 384`.

## Hasil checkpoint kita saat ini

Run awal:

- Sumber: `outputs/unetpp_ham10000_gpu_full/evaluation_epoch4/evaluation_report.md`

| Split | Variant | mIoU | Lesion IoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| val | raw | 0.9130 | 0.8734 | 0.9324 | 0.9475 | 0.9179 |
| val | enhanced | 0.8934 | 0.8466 | 0.9169 | 0.9113 | 0.9226 |
| test | raw | 0.9192 | 0.8815 | 0.9370 | 0.9495 | 0.9249 |
| test | enhanced | 0.8970 | 0.8508 | 0.9194 | 0.9073 | 0.9318 |

Paper-ready fine-tune:

- Sumber: `outputs/unetpp_ham10000_paper_v2/evaluation/evaluation_report.md`
- Setup: fine-tune dari `best.pt` lama dengan loss `BCE + Dice`, learning rate `5e-5`, threshold dipilih dari validation split.

| Split | Variant | mIoU | Lesion IoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| val | raw | 0.9246 | 0.8907 | 0.9422 | 0.9455 | 0.9390 |
| val | enhanced | 0.9008 | 0.8580 | 0.9236 | 0.9039 | 0.9441 |
| test | raw | 0.9332 | 0.9021 | 0.9485 | 0.9521 | 0.9450 |
| test | enhanced | 0.9065 | 0.8649 | 0.9276 | 0.9046 | 0.9518 |

## Delta run lama ke run paper

- Test raw lesion IoU: `0.8815 -> 0.9021`
- Test raw Dice: `0.9370 -> 0.9485`
- Test raw mIoU: `0.9192 -> 0.9332`
- Val raw lesion IoU: `0.8734 -> 0.8907`

Catatan penting:

- Post-processing `enhanced` memang membuat beberapa contoh visual lebih rapi.
- Tetapi secara agregat, `raw` justru lebih baik dari `enhanced`.
- Karena itu Gradio sebaiknya menampilkan `raw mask` sebagai prediksi utama, sedangkan `enhanced mask` tetap disediakan sebagai opsi visual.

## Improvement yang masuk akal untuk next run

1. Ganti loss dari BCE murni ke kombinasi `BCE + Dice` atau loss overlap seperti `Jaccard`.
2. Kalibrasi threshold di validation set, jangan langsung kunci di `0.5`.
3. Coba test-time augmentation untuk inference final.
4. Simpan checkpoint deploy yang ringan agar inference web lebih gampang dipindah ke Hugging Face Spaces.

Status:

- Poin `1` sudah dicoba pada run `unetpp_ham10000_paper_v2`.
- Poin `2` sudah ditambahkan ke evaluator; pada run ini threshold terbaik validation tetap `0.50`.

Update benchmark 30 epoch:

- Benchmark 5 metode sudah dijalankan dengan early stopping: `BCE`, `Dice`, `Jaccard`, `Focal`, dan `BCE + Dice`.
- Pemenang test split adalah `Jaccard`, dengan test raw lesion IoU `0.9050` dan Dice `0.9502`.
- Artefak benchmark: `docs/method_benchmark_30ep/README.md`.
