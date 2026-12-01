# Klasifikasi Kondisi Kipas Pendingin Panel Elektronika (NRP 2 · Soal 45)

Dashboard Streamlit sederhana untuk memantau dan mengklasifikasikan kondisi kipas pendingin panel elektronika dari rekaman suara WAV menggunakan metode **STFT + MFCC + Random Forest**.

## Identitas Proyek
- **Nama**: Muhammad Rajendra Nesha Atmaja
- **NRP**: 2125600002 (No. Urut Spreadsheet: 2)
- **Kelas**: 2 D4 ELKA A — D4 Teknik Elektronika
- **Mata Kuliah**: Matematika 3 (Soal 45)
- **Metode**: STFT + MFCC + Random Forest

## Alur Presentasi (4 Halaman)
1. **1 · Uji & Prediksi Kipas** — Pilih 4 sampel uji bawaan atau unggah file `.wav`, lihat status kondisi (`NORMAL` / `WASPADA` / `ABNORMAL`), peringatan panel, validasi audio, gelombang suara, spektrum FFT, spektrogram STFT, MFCC, dan ringkasan fitur.
2. **2 · Konsep Matematika** — Alur kerja 5 langkah dan 4 poin inti Matematika 3 (*Sampling & Nyquist*, *Jendela Hann & STFT*, *Skala Mel & MFCC / DCT-II*, *Random Forest & Evaluasi*) ditambah demo singkat pengaruh ukuran jendela `N`.
3. **3 · Evaluasi Model** — 5 metrik utama, Confusion Matrix, Kurva ROC, 10 fitur paling berpengaruh, perbandingan 4 model, pengaruh kebisingan (SNR), pengaruh parameter, serta demo latih ulang cepat.
4. **4 · Histori & Laporan** — Rekam jejak dan laporan ringkas khusus hasil pengujian sampel, siap unduh dalam format `.csv` dan `.md`.

## Cara Menjalankan di Lokal
```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
Repositori ini terhubung ke `https://github.com/rajendrassans-afk/dashboard-kipas-mimii.git` (file utama: `app.py`).
Setelah `git push -u origin main --force`, Streamlit Community Cloud akan otomatis memperbarui aplikasi Anda.

## Catatan Validitas
Hasil klasifikasi berupa **prototipe indikatif**, bukan sertifikasi alat. Status anomali berbasis audio tidak otomatis mengidentifikasi jenis kerusakan fisik tertentu tanpa pengecekan langsung.
