## Validasi Sebelum Rilis

- Ringkasan ini diambil dari evaluasi internal pada split `val` dan `test`.
- `Raw mask` dipakai sebagai prediksi utama karena hasil agregatnya paling kuat.
- `Enhanced mask` tetap ditampilkan untuk pembanding visual, terutama saat boundary terlihat lebih rapi setelah post-processing.
- Panel benchmark di bawah dipakai untuk mengecek kasus mudah, sedang, dan sulit sebelum model dipindahkan ke Space final.
- Run aktif untuk rilis ini berasal dari benchmark 5 metode dengan loss `Jaccard`, hasil `test lesion IoU 0.9050` dan `Dice 0.9502`.
