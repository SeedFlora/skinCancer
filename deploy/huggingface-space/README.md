---
title: Skin Lesion Segmentation
sdk: docker
app_port: 7860
suggested_hardware: t4-small
---

# Skin Lesion Segmentation

Gradio app untuk inferensi segmentasi lesi kulit dari checkpoint `UNet++ ResNet50`.

## Model

Letakkan checkpoint inference yang ringan di:

```text
model/best.pt
```

Atau set environment variable:

```text
MODEL_PATH=/app/model/best.pt
```

Kalau checkpoint training aslinya masih besar, export dulu dari root project:

```powershell
python src\export_inference_checkpoint.py `
  --input outputs\unetpp_ham10000_gpu_full\best.pt `
  --output deploy\huggingface-space\model\best.pt
```

Output aplikasi ini:

- `Raw mask` sebagai prediksi utama
- `Enhanced mask` untuk opsi visual
- `Raw overlay` dan `Enhanced overlay`
- Metrik otomatis kalau ground-truth mask ikut diupload
- Panel perbandingan ground truth versus predicted
- Tab benchmark validasi sebelum rilis model

Checkpoint evaluasi saat ini menunjukkan `raw` lebih baik daripada `enhanced` secara agregat, jadi raw dijadikan output utama. Ini bukan alat diagnosis medis.
Kalau checkpoint ini dipush ke repo Space, pakai Git LFS.

## Local Docker Run

```powershell
docker build -t skin-lesion-segmentation .
docker run --gpus all -p 7860:7860 skin-lesion-segmentation
```

Kalau tidak ada GPU:

```powershell
docker run -p 7860:7860 skin-lesion-segmentation
```
